//! Connected vertex clustering and bilateral mesh denoising for preview/export.
//! The input is in TRELLIS.2's unit cube. Only edges entirely within a cell
//! collapse, so disconnected surfaces sharing that cell stay separate.
type V = [f32; 3];
type Tri = [u32; 3];

fn root(set: &mut [i32], mut i: usize) -> usize {
    while set[i] >= 0 {
        let p = set[i] as usize;
        if set[p] >= 0 {
            set[i] = set[p];
        }
        i = p;
    }
    i
}

fn join(set: &mut [i32], a: usize, b: usize) {
    let mut a = root(set, a);
    let mut b = root(set, b);
    if a != b {
        if set[b] < set[a] {
            std::mem::swap(&mut a, &mut b);
        }
        set[a] += set[b];
        set[b] = a as i32;
    }
}

fn cluster(p: &[f32], f: &[u32], scale: f32) -> (Vec<usize>, Vec<Tri>) {
    let key = |x: f32| ((x + 0.51) * scale) as u32;
    let cells: Vec<_> = p
        .chunks_exact(3)
        .map(|v| key(v[0]) << 20 | key(v[1]) << 10 | key(v[2]))
        .collect();
    let mut set = vec![-1; cells.len()];
    for t in f.chunks_exact(3) {
        for j in 0..3 {
            let a = t[j] as usize;
            let b = t[(j + 1) % 3] as usize;
            if cells[a] == cells[b] {
                join(&mut set, a, b);
            }
        }
    }
    let map: Vec<_> = (0..set.len()).map(|v| root(&mut set, v)).collect();
    let mut tris = Vec::new();
    for t in f.chunks_exact(3) {
        let mut tri = [t[0], t[1], t[2]].map(|i| map[i as usize] as u32);
        let [a, b, c] = tri;
        if a == b || a == c || b == c {
            continue;
        }
        if b < a && b < c {
            tri.rotate_left(1);
        } else if c < a && c < b {
            tri.rotate_right(1);
        }
        tris.push(tri);
    }
    // Canonicalize cyclic rotations and discard coincident faces of either winding.
    let key = |t: &Tri| [t[0], t[1].min(t[2]), t[1].max(t[2])];
    tris.sort_unstable_by_key(key);
    tris.dedup_by_key(|t| key(t));
    (map, tris)
}

fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: &mut V, b: V, w: f32) {
    for k in 0..3 {
        a[k] += b[k] * w;
    }
}
fn unit(v: V) -> V {
    let l = dot(v, v).sqrt().max(1e-18);
    v.map(|x| x / l)
}
fn normal(p: &[V], t: Tri) -> V {
    let [a, b, c] = t.map(|i| p[i as usize]);
    let [x, y, z] = sub(b, a);
    let [u, v, w] = sub(c, a);
    [y * w - z * v, z * u - x * w, x * v - y * u]
}

// Prefer the larger face when several folded triangles compete for one
// edge. Reject a face as a unit before recording any of its three edges.
fn clean(p: &mut Vec<V>, rgb: &mut Vec<V>, f: &mut Vec<Tri>) {
    let mut ranked = Vec::with_capacity(f.len());
    for (i, &t) in f.iter().enumerate() {
        let n = normal(p, t);
        ranked.push((dot(n, n).to_bits(), i));
    }
    ranked.sort_unstable_by(|a, b| b.cmp(a));
    let mut head = vec![u32::MAX; p.len()];
    let mut edges: Vec<(u32, u32, u8)> = Vec::new();
    let mut keep = vec![false; f.len()];
    'face: for (area, i) in ranked {
        if f32::from_bits(area) < 1e-23 {
            break;
        }
        let t = f[i];
        let mut e = [0; 3];
        for k in 0..3 {
            let a = t[k].min(t[(k + 1) % 3]) as usize;
            let b = t[k].max(t[(k + 1) % 3]);
            let mut j = head[a];
            while j != u32::MAX && edges[j as usize].0 != b {
                j = edges[j as usize].1;
            }
            if j == u32::MAX {
                j = edges.len() as u32;
                edges.push((b, head[a], 0));
                head[a] = j;
            }
            if edges[j as usize].2 >= 2 {
                continue 'face;
            }
            e[k] = j;
        }
        for j in e {
            edges[j as usize].2 += 1;
        }
        keep[i] = true;
    }
    let mut kept = keep.into_iter();
    f.retain(|_| kept.next().unwrap());
    // Follow short boundary cycles. A fresh center vertex avoids
    // reusing diagonals of a nearby thin sheet.
    let mut open = vec![Vec::new(); p.len()];
    for (a, &start) in head.iter().enumerate() {
        let mut j = start;
        while j != u32::MAX {
            let (b, next, n) = edges[j as usize];
            if n == 1 {
                open[a].push(b);
                open[b as usize].push(a as u32);
            }
            j = next;
        }
    }
    fn cycle(a: u32, open: &[Vec<u32>], ring: &mut Vec<u32>, budget: &mut u32) -> bool {
        if ring.len() > 12 || *budget == 0 {
            return false;
        }
        *budget -= 1;
        for &b in &open[a as usize] {
            if b == ring[0] && ring.len() >= 3 {
                return true;
            }
            if ring.contains(&b) {
                continue;
            }
            ring.push(b);
            if cycle(b, open, ring, budget) {
                return true;
            }
            ring.pop();
        }
        false
    }
    for a in 0..open.len() as u32 {
        if open[a as usize].len() < 2 {
            continue;
        }
        let mut ring = vec![a];
        while cycle(a, &open, &mut ring, &mut 128) {
            let mid = p.len() as u32;
            for values in [&mut *p, &mut *rgb] {
                let mut v = [0.; 3];
                for &i in &ring {
                    add(&mut v, values[i as usize], 1. / ring.len() as f32);
                }
                values.push(v);
            }
            for i in 0..ring.len() {
                let x = ring[i];
                let y = ring[(i + 1) % ring.len()];
                f.push([x, y, mid]);
                open[x as usize].retain(|&v| v != y);
                open[y as usize].retain(|&v| v != x);
            }
            ring.truncate(1);
        }
    }
}

// Bilateral approximation of the upstream normal filter. Average the
// local planes with area weighting and suppress contributions across a
// crease. Move along the filtered normals, preserving tangential detail.
fn denoise(p: &mut [V], f: &[Tri]) {
    let mut vertex = vec![[0.; 3]; p.len()];
    let mut update = vertex.clone();
    let mut weight = vec![0.0_f32; p.len()];
    for _ in 0..4 {
        vertex.fill([0.; 3]);
        update.fill([0.; 3]);
        weight.fill(0.);
        for &t in f {
            let n = normal(p, t);
            for i in t {
                add(&mut vertex[i as usize], n, 1.);
            }
        }
        vertex.iter_mut().for_each(|n| *n = unit(*n));
        for &t in f {
            let mut center = [0.; 3];
            let n = unit(normal(p, t));
            let mut sum = n;
            for i in t {
                let u = vertex[i as usize];
                let s = dot(u, n).max(0.);
                add(&mut sum, u, 2. * s * s * s * s);
                add(&mut center, p[i as usize], 1. / 3.);
            }
            let filtered = unit(sum);
            for i in t.map(|i| i as usize) {
                add(&mut update[i], filtered, dot(filtered, sub(center, p[i])));
                weight[i] += 1.;
            }
        }
        for i in 0..p.len() {
            add(&mut p[i], update[i], 1.5 / weight[i].max(1.));
        }
    }
}

/// Reduce an indexed TRELLIS mesh to approximately the requested face count.
/// Colors are averaged in linear light. Recompute normals after this pass.
pub fn simplify(
    positions: &mut Vec<f32>,
    indices: &mut Vec<u32>,
    colors: &mut Vec<f32>,
    target: usize,
) {
    let count = indices.len() / 3;
    if count <= target || target == 0 {
        return;
    }
    // A surface covering k cells scales roughly with the square of grid resolution.
    let mut scale = 430. * (target as f32 / count as f32).sqrt();
    let (mut map, mut tris) = cluster(positions, indices, scale);
    for _ in 0..2 {
        if tris.len().abs_diff(target) < target / 20 {
            break;
        }
        scale = (scale * (target as f32 / tris.len().max(1) as f32).sqrt()).clamp(1., 900.);
        (map, tris) = cluster(positions, indices, scale);
    }
    if tris.is_empty() {
        return;
    }
    let mut ids = vec![u32::MAX; map.len()];
    let mut n = 0;
    for v in tris.iter_mut().flatten() {
        let id = &mut ids[*v as usize];
        if *id == u32::MAX {
            *id = n;
            n += 1;
        }
        *v = *id;
    }
    let mut p = vec![[0.; 3]; n as usize];
    let mut rgb = p.clone();
    let mut size = vec![0.; p.len()];
    for (i, j) in map.into_iter().enumerate() {
        let id = ids[j];
        if id == u32::MAX {
            continue;
        }
        let v = id as usize;
        for k in 0..3 {
            p[v][k] += positions[i * 3 + k];
            if !colors.is_empty() {
                rgb[v][k] += colors[i * 3 + k];
            }
        }
        size[v] += 1.;
    }
    for i in 0..p.len() {
        p[i] = p[i].map(|v| v / size[i]);
        rgb[i] = rgb[i].map(|v| v / size[i]);
    }
    clean(&mut p, &mut rgb, &mut tris);
    let mut set = vec![-1; p.len()];
    for &[a, b, c] in &tris {
        join(&mut set, a as usize, b as usize);
        join(&mut set, a as usize, c as usize);
    }
    let min = (*set.iter().min().unwrap()).max(-24);
    tris.retain(|t| {
        let r = root(&mut set, t[0] as usize);
        set[r] <= min
    });
    if tris.is_empty() {
        return;
    }
    denoise(&mut p, &tris);
    let colored = !colors.is_empty();
    let mut remap = vec![u32::MAX; p.len()];
    positions.clear();
    colors.clear();
    indices.clear();
    for i in tris.into_iter().flatten().map(|v| v as usize) {
        if remap[i] == u32::MAX {
            remap[i] = (positions.len() / 3) as u32;
            positions.extend_from_slice(&p[i]);
            if colored {
                colors.extend_from_slice(&rgb[i]);
            }
        }
        indices.push(remap[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clustered_plane_preserves_index_bounds_and_vertex_colors() {
        let mut positions = vec![];
        let mut indices = vec![];
        for i in 0..64u32 {
            for j in 0..64u32 {
                positions.extend([i as f32 / 128. - 0.25, 0., j as f32 / 128. - 0.25]);
                let a = i * 64 + j;
                if i < 63 && j < 63 {
                    indices.extend([a, a + 1, a + 64, a + 1, a + 65, a + 64]);
                }
            }
        }
        let mut colors = vec![0.5; positions.len()];
        simplify(&mut positions, &mut indices, &mut colors, 700);
        assert!(!indices.is_empty() && indices.len() < 63 * 63 * 6);
        assert_eq!(positions.len(), colors.len());
        assert!(positions.iter().all(|v| v.is_finite()));
        assert!(colors.iter().all(|v| (*v - 0.5).abs() < 1e-4));
        assert!(indices.iter().all(|&i| i as usize * 3 < positions.len()));
    }
}
