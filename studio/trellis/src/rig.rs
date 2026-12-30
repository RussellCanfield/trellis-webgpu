//! Upright humanoids in a unit-height, Y-up frame, facing +Z.
//! Bone order: hips, spine, chest, neck, head, then left/right arm and leg chains.
use std::collections::VecDeque;
use wasm_bindgen::prelude::*;

type Point = [f32; 3];
const COUNT: usize = 17;
fn lerp(a: Point, b: Point, t: f32) -> Point {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

// Sample triangles as well as vertices so low-poly inputs have cross sections.
fn surface(v: &[f32], faces: &[u32], mut visit: impl FnMut(Point)) -> Result<(), JsValue> {
    if v.is_empty()
        || !v.len().is_multiple_of(3)
        || faces.is_empty()
        || !faces.len().is_multiple_of(3)
        || !v.iter().all(|x| x.is_finite() && x.abs() <= 4.)
        || faces.iter().any(|&i| i as usize >= v.len() / 3)
    {
        return Err(JsValue::from_str("Invalid humanoid geometry"));
    }
    let point = |i: u32| {
        let k = 3 * i as usize;
        [v[k], v[k + 1], v[k + 2]]
    };
    for p in v.chunks_exact(3) {
        visit([p[0], p[1], p[2]])
    }
    let mut budget = 24_000_000usize;
    for f in faces.chunks_exact(3) {
        let (a, b, c) = (point(f[0]), point(f[1]), point(f[2]));
        let mut length = 0f32;
        for d in 0..3 {
            length = length.max(a[d].max(b[d]).max(c[d]) - a[d].min(b[d]).min(c[d]))
        }
        let n = (length * 135.).ceil() as usize;
        if n <= 1 {
            continue;
        }
        budget = budget
            .checked_sub((n + 1) * (n + 1))
            .ok_or_else(|| JsValue::from_str("Mesh is too complex to fit. Simplify it first."))?;
        for i in 0..n {
            let u = i as f32 / n as f32;
            let l = lerp(a, b, u);
            let r = lerp(c, b, u);
            for j in 0..=n - i {
                visit(lerp(l, r, j as f32 / (n - i) as f32))
            }
        }
    }
    Ok(())
}

#[wasm_bindgen]
pub fn fit_humanoid(v: &[f32], faces: &[u32]) -> Result<Vec<f32>, JsValue> {
    let mut slices = vec![Vec::new(); 101];
    surface(v, faces, |p| {
        slices[(p[1] * 100.).round().clamp(0., 100.) as usize].push(p)
    })?;
    let width: Vec<f32> = (0usize..101)
        .map(|i| {
            slices[i.saturating_sub(1)..=(i + 1).min(100)]
                .iter()
                .flatten()
                .map(|p| p[0].abs())
                .fold(0., f32::max)
        })
        .collect();
    // The neck is a local minimum below the head. Prefer a strong constriction
    // even when the head is as wide as the entire body.
    let mut neck = 84;
    let mut score = 0.;
    for y in 51..90 {
        let above = width[y + 3..=y + 10].iter().copied().fold(0., f32::max);
        let below = width[y - 10..y - 2].iter().copied().fold(0., f32::max);
        let s = (above - width[y]).min(below - width[y]);
        if s > score && width[y] > 0.01 {
            score = s;
            neck = y
        }
    }
    let neck = neck as f32 / 100.;
    let crotch = (12..(neck * 68.) as usize)
        .find(|&i| (i..i + 3).all(|j| slices[j].iter().any(|p| p[0].abs() < 0.014)))
        .map(|i| i as f32 / 100.)
        .filter(|&h| h > 0.28 * neck)
        .unwrap_or(neck * 0.52);
    let hip = crotch + 0.07 * neck;
    let shoulder = neck - 0.105 * neck;
    let center = |y: f32, x: f32, radius: f32| {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let k = (y * 100.).round().clamp(1., 99.) as usize;
        for p in slices[k - 1..=k + 1]
            .iter()
            .flatten()
            .filter(|p| (p[0] - x).abs() < radius)
        {
            for d in 0..3 {
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d])
            }
        }
        if lo[0].is_finite() {
            [(lo[0] + hi[0]) * 0.5, y, (lo[2] + hi[2]) * 0.5]
        } else {
            [x, y, 0.]
        }
    };
    let mut joints = Vec::new();
    for y in [
        hip,
        (hip + shoulder) * 0.5,
        shoulder,
        neck,
        neck + 0.26 * (1. - neck),
    ] {
        joints.push([0., y, center(y, 0., 0.04)[2]])
    }
    let spread = width[(hip * 100.) as usize..(neck * 100.) as usize]
        .iter()
        .copied()
        .fold(0., f32::max);
    let extent = width[((shoulder - 0.035) * 100.) as usize];
    let sx = (extent * 0.69).clamp(0.085, 0.11 + 0.23 * (0.84 - neck).max(0.));
    for side in [1., -1.] {
        joints.push([side * sx, shoulder, center(shoulder, side * sx, 0.035)[2]]);
        for t in [0.5, 1.] {
            // Horizontal and raised diagonal arms have a longer lateral reach.
            let reach = spread - sx;
            let y = shoulder - t * 0.36 * neck;
            let band = (y * 100.) as usize;
            let outer = width[band];
            let x = side * (outer - (0.035 + 0.14 * (0.84 - neck).max(0.))).max(sx);
            let mut p = center(y, x, 0.065);
            if reach > 0.25 {
                let x = side * (sx + t * reach * 0.86);
                let mut bottom = 1f32;
                let mut top = 0f32;
                for q in slices
                    .iter()
                    .flatten()
                    .filter(|q| (q[0] - x).abs() < 0.016 && q[1] < neck + 0.04 && q[1] > hip * 0.65)
                {
                    bottom = bottom.min(q[1]);
                    top = top.max(q[1]);
                }
                if top > bottom {
                    p = center((bottom + top) * 0.5, x, 0.02);
                    p[0] = x;
                }
            }
            joints.push(p);
        }
    }
    for side in [1., -1.] {
        let mut knee = center(hip * 0.54, side * 0.093, 0.092);
        let mut foot = center(hip * 0.2, side * knee[0].abs(), 0.087);
        foot[2] = knee[2] - 0.008;
        joints.push([knee[0] * 0.84, hip, joints[0][2]]);
        knee[2] += 0.012;
        joints.push(knee);
        joints.push(foot)
    }
    Ok(joints.into_iter().flatten().collect())
}

// Occupied-cell distances keep arms from pulling the torso through empty space.
// Flood fill external air, then propagate each bone's distance inside the solid.
const N: usize = 96;
const PLANE: usize = N * N;
const TOTAL: usize = N * PLANE;
fn neighbors(i: usize) -> [usize; 6] {
    [i - 1, i + 1, i - N, i + N, i - PLANE, i + PLANE]
}
fn inside(i: usize) -> bool {
    [i % N, i / N % N, i / PLANE]
        .iter()
        .all(|&x| x > 0 && x < N - 1)
}
fn distance(p: Point, a: Point, b: Point) -> f32 {
    let mut dot = 0.;
    let mut length = 0.;
    for i in 0..3 {
        dot += (p[i] - a[i]) * (b[i] - a[i]);
        length += (b[i] - a[i]).powi(2);
    }
    let q = lerp(a, b, (dot / length.max(1e-10)).clamp(0., 1.));
    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
}

#[wasm_bindgen]
pub fn bind_humanoid(
    v: &[f32],
    faces: &[u32],
    j: &[f32],
    rigid: bool,
) -> Result<Vec<f32>, JsValue> {
    if j.len() != 3 * COUNT || !j.iter().all(|x| x.is_finite()) {
        return Err(JsValue::from_str("Invalid joints"));
    }
    let joint = |i: usize| [j[3 * i], j[3 * i + 1], j[3 * i + 2]];
    let span = v
        .chunks_exact(3)
        .map(|p| 2. * p[0].abs().max(p[2].abs()))
        .fold(1., f32::max);
    let scale = (N - 5) as f32 / span;
    let grid = |p: Point| {
        let bin = |x: f32| (x * scale + (N / 2) as f32).clamp(1., (N - 3) as f32);
        [bin(p[0]), bin(p[1] - 0.5), bin(p[2])]
    };
    let cell = |p: Point| p[0] as usize + p[1] as usize * N + p[2] as usize * PLANE;
    let mut solid = vec![0u8; TOTAL];
    surface(v, faces, |p| solid[cell(grid(p))] = 1)?;
    // Temporarily thicken the sampled shell to seal sub-voxel cracks.
    for i in PLANE..TOTAL - PLANE {
        if solid[i] == 1 {
            for k in neighbors(i) {
                if solid[k] == 0 {
                    solid[k] = 3
                }
            }
        }
    }
    let mut queue = VecDeque::new();
    queue.push_back(1 + N + PLANE);
    while let Some(i) = queue.pop_front() {
        if solid[i] != 0 {
            continue;
        }
        solid[i] = 2;
        for k in neighbors(i) {
            if solid[k] == 0 && inside(k) {
                queue.push_back(k)
            }
        }
    }
    let outside = solid.clone();
    for i in PLANE..TOTAL - PLANE {
        if outside[i] == 3 && neighbors(i).iter().any(|&k| outside[k] == 2) {
            solid[i] = 2
        }
    }
    let mut best = vec![[(f32::INFINITY, 0usize); 4]; v.len() / 3];
    let mut dist = vec![u16::MAX; TOTAL];
    for bone in 0..COUNT {
        let start = joint(bone);
        let end = match bone {
            3 => lerp(start, joint(4), 0.28),
            4 => [start[0], 0.99, start[2]],
            7 | 10 => lerp(joint(bone - 1), start, 1.55),
            13 | 16 => [start[0], 0.02, start[2] + 0.08],
            _ => joint(bone + 1),
        };
        let a = lerp(start, end, 0.11);
        let b = lerp(start, end, 0.89);
        dist.fill(u16::MAX);
        for i in 0..=128 {
            let k = cell(grid(lerp(a, b, i as f32 / 128.)));
            if solid[k] != 2 && dist[k] != 0 {
                queue.push_back(k);
                dist[k] = 0
            }
        }
        while let Some(i) = queue.pop_front() {
            for k in neighbors(i) {
                if solid[k] != 2 && dist[k] == u16::MAX && inside(k) {
                    dist[k] = dist[i].saturating_add(1);
                    queue.push_back(k)
                }
            }
        }
        for (p, top) in v.chunks_exact(3).zip(&mut best) {
            let p = [p[0], p[1], p[2]];
            let euclidean = distance(p, a, b);
            let d = dist[cell(grid(p))];
            // Disconnected clothing, thin sheets and unsealed meshes still
            // need weights. Prefer a reachable bone on closed components.
            let mut cost = if d == u16::MAX {
                euclidean + 0.13
            } else {
                euclidean * 0.48 + (d as f32 / scale) * 0.38
            };
            // Broad heads and short torsos otherwise tend to bind to nearby
            // shoulders. Limit this prior to the region above both arms.
            let neck = joint(3)[1];
            let ceiling = (5..11).map(|i| joint(i)[1]).fold(neck, f32::max);
            if bone != 4 {
                cost += (p[1] - ceiling - 0.01).max(0.) * 2.;
            }
            if (5..=10).contains(&bone) {
                cost += (p[1] - ceiling + 0.035).max(0.) * 2.;
                let arm = if bone < 8 { 5 } else { 8 };
                let shoulder = joint(arm);
                let elbow = joint(arm + 1);
                // Keep broad chests and the sides of the abdomen out of the
                // upper arm envelope, even on characters with short arms.
                let t = ((shoulder[1] - p[1]) / (shoulder[1] - elbow[1]).max(0.04)).clamp(0., 1.);
                let inner = lerp(shoulder, elbow, t)[0].abs() - 0.04;
                cost += (inner - p[0].abs()).max(0.) * 4.;
                cost += (euclidean - 0.085).max(0.) * 1.8;
                cost += (p[1] - shoulder[1] - 0.005).max(0.) * 2.;
            }
            if bone >= 11 {
                cost += (p[1] - joint(0)[1]).max(0.) * 1.8
            }
            if cost < top[3].0 {
                top[3] = (cost, bone);
                for k in (1..4).rev() {
                    if top[k].0 < top[k - 1].0 {
                        top.swap(k, k - 1)
                    }
                }
            }
        }
    }
    let mut result = Vec::with_capacity(best.len() * 8);
    for top in best {
        let mut weights = [0.; 4];
        if rigid {
            weights[0] = 1.
        } else {
            for i in 0..4 {
                weights[i] = ((top[0].0 - top[i].0) * 88.).exp()
            }
        }
        for w in &mut weights {
            if *w < 0.0001 {
                *w = 0.;
            }
        }
        let sum = weights.iter().sum::<f32>();
        for i in 0..4 {
            result.push(if weights[i] == 0. {
                0.
            } else {
                top[i].1 as f32
            })
        }
        result.extend(weights.map(|w| w / sum));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalized_weights_and_welded_seams() {
        let v = [-0.3, 0., 0., 0.3, 0., 0., 0., 1., 0., 0., 1., 0.];
        let f = [0, 1, 2];
        let j = fit_humanoid(&v, &f).unwrap();
        assert_eq!(j.len(), 51);
        for rigid in [false, true] {
            let r = bind_humanoid(&v, &f, &j, rigid).unwrap();
            assert_eq!(&r[16..24], &r[24..32]);
            for t in r.chunks_exact(8) {
                assert!(t[..4].iter().all(|i| (0.0..17.0).contains(i)));
                assert!((t[4..].iter().sum::<f32>() - 1.).abs() < 1e-5);
                if rigid {
                    assert_eq!(t[4], 1.)
                }
            }
        }
    }
}
