//! Rasterize a one-voxel shell around the noisy dual-grid triangles.
//! Only the exterior survives. Marching cubes shares intersections across
//! cells and uses the same checkerboard decision on both sides of a face.
use super::*;
use anyhow::{ensure, Result};
include!(concat!(env!("OUT_DIR"), "/cases.rs"));

const N: usize = 513;
const SCALE: f32 = 512. * 512. / 515.;
const ISO: u8 = 128;

fn segment(a: V, b: V, p: V) -> (f32, V) {
    let e = sub(b, a);
    let mut v = sub(p, a);
    let t = (dot(v, e) / dot(e, e).max(1e-20)).clamp(0., 1.);
    add(&mut v, e, -t);
    (dot(v, v), sub(p, v))
}

pub(super) fn closest([a, b, c]: [V; 3], p: V) -> (f32, V) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let v = sub(p, a);
    let (u, w, r) = (dot(ab, ab), dot(ac, ac), dot(ab, ac));
    let (s, t) = (dot(v, ab), dot(v, ac));
    let det = u * w - r * r;
    let (x, y) = (s * w - t * r, t * u - s * r);
    if det > 1e-9 && x >= 0. && y >= 0. && x + y <= det {
        let mut q = a;
        add(&mut q, ab, x / det);
        add(&mut q, ac, y / det);
        (dot(sub(q, p), sub(q, p)), q)
    } else {
        [segment(a, b, p), segment(b, c, p), segment(c, a, p)]
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap()
    }
}

fn shell<const N: usize>(p: &[V], f: &[Tri], field: &mut [u8]) {
    let plane = N * N;
    for t in f {
        let tri = t.map(|i| p[i as usize].map(|x| x * SCALE + (N / 2) as f32));
        let [xs, ys, zs] = [0, 1, 2].map(|k| {
            let [a, b, c] = tri.map(|v| v[k]);
            let lo = (a.min(b).min(c) - 1.5).ceil() as usize;
            let hi = (a.max(b).max(c) + 1.5) as usize;
            lo.max(1)..=hi.min(N - 2)
        });
        for z in zs {
            for y in ys.clone() {
                let row = &mut field[z * plane + y * N..][..N];
                for x in xs.clone() {
                    let d = closest(tri, [x as f32, y as f32, z as f32]).0;
                    if d < 4. {
                        row[x] = row[x].min((d.sqrt() * 128.) as u8);
                    }
                }
            }
        }
    }
}

// Flood exterior spans along x. Reserve the high bit for visited samples
// by encoding the unsigned distance to the surface in the lower seven.
fn fill<const N: usize>(field: &mut [u8]) {
    let plane = N * N;
    for d in field.iter_mut() {
        *d >>= 1;
    }
    let mut stack = vec![0];
    while let Some(i) = stack.pop() {
        if !(64..128).contains(&field[i]) {
            continue;
        }
        let row = i / N * N;
        let mut a = i;
        let mut b = i + 1;
        while a > row && (64..128).contains(&field[a - 1]) {
            a -= 1;
        }
        while b < row + N && (64..128).contains(&field[b]) {
            b += 1;
        }
        for d in &mut field[a..b] {
            *d |= 128;
        }
        let y = row % plane;
        for (valid, off) in [
            (y != 0, 0usize.wrapping_sub(N)),
            (y != plane - N, N),
            (row >= plane, 0usize.wrapping_sub(plane)),
            (row < field.len() - plane, plane),
        ] {
            if !valid {
                continue;
            }
            let mut open = false;
            for j in a..b {
                let k = j.wrapping_add(off);
                let outside = (64..128).contains(&field[k]);
                if outside && !open {
                    stack.push(k);
                }
                open = outside;
            }
        }
    }
    for d in field.iter_mut() {
        *d = if *d >= 128 {
            (*d - 128) * 2
        } else {
            (*d).min(63) * 2
        };
    }
}

fn surface<const N: usize>(field: &[u8]) -> Result<(Vec<V>, Vec<Tri>)> {
    let plane = N * N;
    let mut prev = vec![[0u32; 3]; plane];
    let mut curr = prev.clone();
    let (mut p, mut f) = (vec![], vec![]);
    for z in 1..N {
        for y in 1..N {
            let mut mask = 0;
            for x in 1..N {
                let i = y * N + x;
                let j = z * plane + i;
                let d = field[j];
                mask = ((mask & 0xaa) >> 1)
                    | (((field[j - plane - N] < ISO) as usize) << 1)
                    | (((field[j - plane] < ISO) as usize) << 3)
                    | (((field[j - N] < ISO) as usize) << 5)
                    | (((d < ISO) as usize) << 7);
                if mask == 0 || mask == 255 {
                    continue;
                }
                ensure!(
                    p.len() < 6_000_000,
                    "Surface too complex for browser memory"
                );
                for (axis, delta) in [1, N, plane].into_iter().enumerate() {
                    let a = field[j - delta];
                    if (a < ISO) != (d < ISO) {
                        curr[i][axis] = p.len() as u32;
                        let mut v = [x, y, z].map(|k| k as f32 - (N / 2) as f32);
                        v[axis] -= ((d as f32 - 127.) / (d as f32 - a as f32)).clamp(0.08, 0.92);
                        p.push(v.map(|s| s / SCALE));
                    }
                }
                let ids = [
                    prev[i - N][0],
                    prev[i][0],
                    curr[i - N][0],
                    curr[i][0],
                    prev[i - 1][1],
                    prev[i][1],
                    curr[i - 1][1],
                    curr[i][1],
                    curr[i - N - 1][2],
                    curr[i - N][2],
                    curr[i - 1][2],
                    curr[i][2],
                ];
                for &t in CASES[mask] {
                    f.push(t.map(|e| ids[e]));
                }
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    ensure!(!f.is_empty(), "No surface after mesh repair");
    Ok((p, f))
}

const END: u32 = u32::MAX;
// A linked list of incident corners at each vertex allows local edits
// without allocating a separate growable list per vertex.
struct Rings {
    head: Vec<u32>,
    next: Vec<u32>,
}
impl Rings {
    fn new(n: usize, f: &[Tri]) -> Self {
        let mut head = vec![END; n];
        let mut next = Vec::with_capacity(f.len() * 3);
        for &i in f.iter().flatten() {
            next.push(std::mem::replace(&mut head[i as usize], next.len() as u32));
        }
        Self { head, next }
    }
    fn corners(&self, i: u32) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(self.head[i as usize]), |&c| {
            self.next.get(c as usize).copied()
        })
        .take_while(|&c| c != END)
        .map(|c| c as usize)
    }
    fn unlink(&mut self, i: u32, c: u32) {
        let mut slot = &mut self.head[i as usize];
        let next = self.next[c as usize];
        while *slot != c {
            let j = *slot as usize;
            slot = &mut self.next[j];
        }
        *slot = next;
    }
    fn collapse(&mut self, p: &mut [V], f: &mut [Tri], a: u32, b: u32) -> bool {
        let mut mid = p[a as usize];
        add(&mut mid, sub(p[b as usize], p[a as usize]), 0.5);
        // Link condition on closed triangular surfaces: precisely two
        // common neighbours. Also reject a tetrahedron's last four faces.
        let mut common = [END; 2];
        let mut count = 0;
        for c in self.corners(a) {
            let v = f[c / 3][(c + 1) % 3];
            if self.corners(b).any(|d| f[d / 3][(d + 1) % 3] == v) {
                if count == 2 {
                    return false;
                }
                common[count] = v;
                count += 1;
            }
        }
        if count != 2 {
            return false;
        }
        let mut cap = [false; 2];
        for (k, i) in [a, b].into_iter().enumerate() {
            for c in self.corners(i) {
                let t = f[c / 3];
                if t.contains(&a) && t.contains(&b) {
                    continue;
                }
                cap[k] |= t.contains(&common[0]) && t.contains(&common[1]);
                let n = normal(p, t);
                let local = [mid, p[t[(c + 1) % 3] as usize], p[t[(c + 2) % 3] as usize]];
                let m = normal(&local, [0, 1, 2]);
                let s = dot(n, m);
                if s <= 0. || s * s < 0.15 * dot(n, n) * dot(m, m) {
                    return false;
                }
            }
        }
        if cap[0] && cap[1] {
            return false;
        }
        p[a as usize] = mid;
        while self.head[b as usize] != END {
            let c = self.head[b as usize] as usize;
            let t = &mut f[c / 3];
            if t.contains(&a) {
                for (k, &i) in t.iter().enumerate() {
                    self.unlink(i, ((c / 3) * 3 + k) as u32);
                }
                *t = [END; 3];
            } else {
                t[c % 3] = a;
                self.head[b as usize] = self.next[c];
                self.next[c] = std::mem::replace(&mut self.head[a as usize], c as u32);
            }
        }
        true
    }
}

fn simplify(p: &mut Vec<V>, f: &mut Vec<Tri>, target: usize) {
    if target == 0 || f.len() <= target {
        return;
    }
    let mut rings = Rings::new(p.len(), f);
    let mut count = f.len();
    let mut threshold = 0.7 / SCALE;
    while count > target && threshold < 0.1 {
        let mut touched = vec![false; p.len()];
        for i in 0..p.len() {
            if touched[i] || rings.head[i] == END {
                continue;
            }
            let mut best = threshold * threshold;
            let mut other = END;
            for c in rings.corners(i as u32) {
                let b = f[c / 3][(c + 1) % 3];
                if touched[b as usize] {
                    continue;
                }
                let e = sub(p[i], p[b as usize]);
                let d = dot(e, e);
                if d < best {
                    best = d;
                    other = b;
                }
            }
            if other != END && rings.collapse(p, f, i as u32, other) {
                touched[i] = true;
                count -= 2;
                if count <= target {
                    break;
                }
            }
        }
        threshold *= 1.28;
    }
    f.retain(|t| t[0] != END);
    let mut map = vec![END; p.len()];
    let mut n = 0;
    for (i, h) in rings.head.iter().enumerate() {
        if *h != END {
            map[i] = n as u32;
            p[n] = p[i];
            n += 1;
        }
    }
    p.truncate(n);
    for i in f.iter_mut().flatten() {
        *i = map[*i as usize];
    }
}

// Geometry is final before the material transformer starts. Split CPU work
// at deterministic boundaries so each GPU step can hide a slice of repair.
// A short sampler or geometry-only request drains the same stages in finish.
enum Stage {
    Raster,
    Extract,
    Smooth,
    Reduce,
    Done,
}
pub(crate) struct Repair<'a, const SIDE: usize = N> {
    raw: &'a [V],
    remaining: &'a [Tri],
    target: usize,
    stage: Stage,
    field: Vec<u8>,
    p: Vec<V>,
    f: Vec<Tri>,
}

impl<'a, const SIDE: usize> Repair<'a, SIDE> {
    pub(crate) fn new(raw: &'a [V], f: &'a [Tri], target: usize) -> Self {
        Self {
            raw,
            remaining: f,
            target,
            stage: Stage::Raster,
            field: vec![],
            p: vec![],
            f: vec![],
        }
    }

    pub(crate) fn advance(&mut self, status: impl Fn(&str)) -> Result<()> {
        self.stage = match self.stage {
            Stage::Raster => {
                if self.field.is_empty() {
                    status("Repairing mesh");
                    self.field.resize(SIDE * SIDE * SIDE, 255);
                }
                let (batch, rest) = self.remaining.split_at(self.remaining.len().min(600_000));
                shell::<SIDE>(self.raw, batch, &mut self.field);
                self.remaining = rest;
                if rest.is_empty() {
                    Stage::Extract
                } else {
                    Stage::Raster
                }
            }
            Stage::Extract => {
                status("Extracting exterior surface");
                let mut field = std::mem::take(&mut self.field);
                fill::<SIDE>(&mut field);
                (self.p, self.f) = surface::<SIDE>(&field)?;
                Stage::Smooth
            }
            Stage::Smooth => {
                status("Smoothing surface");
                denoise(&mut self.p, &self.f);
                if self.target == 0 {
                    Stage::Done
                } else {
                    Stage::Reduce
                }
            }
            Stage::Reduce => {
                status("Simplifying mesh");
                simplify(&mut self.p, &mut self.f, self.target);
                Stage::Done
            }
            Stage::Done => Stage::Done,
        };
        Ok(())
    }

    pub(crate) fn finish(mut self, status: impl Fn(&str)) -> Result<(Vec<V>, Vec<Tri>)> {
        while !matches!(self.stage, Stage::Done) {
            self.advance(&status)?;
        }
        Ok((self.p, self.f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::mesh::adjacency;

    fn closed(p: &[V], f: &[Tri]) {
        let idx = f.as_flattened();
        for (i, j) in adjacency(idx, p.len()).into_iter().enumerate() {
            assert_ne!(j, END, "open or non-manifold edge at corner {i}");
            assert_ne!(idx[i], idx[j as usize], "inconsistent winding");
        }
        let volume = f
            .iter()
            .map(|&t| dot(p[t[0] as usize], normal(p, t)))
            .sum::<f32>();
        assert!(volume > 0.);
    }

    #[test]
    fn open_sheet_with_duplicate_and_reversed_faces_becomes_closed() {
        let corners = [
            [0.01, 0.01, 0.],
            [-0.01, 0.01, 0.],
            [-0.01, -0.01, 0.],
            [0.01, -0.01, 0.],
        ];
        let faces = [[0, 1, 2], [0, 1, 2], [0, 3, 2]];
        let mut field = vec![255; 21 * 21 * 21];
        shell::<21>(&corners, &faces, &mut field);
        fill::<21>(&mut field);
        let (mut p, mut f) = surface::<21>(&field).unwrap();
        closed(&p, &f);
        denoise(&mut p, &f);
        simplify(&mut p, &mut f, 120);
        assert_eq!(f.len(), 120);
        for steps in [0, 1, 2, 3, 4, 12] {
            let mut job = Repair::<21>::new(&corners, &faces, 120);
            for _ in 0..steps {
                job.advance(|_| {}).unwrap();
            }
            let (points, faces) = job.finish(|_| {}).unwrap();
            assert_eq!(points, p);
            assert_eq!(faces, f);
        }
        closed(&p, &f);
    }

    #[test]
    fn checkerboard_ambiguity_and_enclosed_void() {
        let mut field = vec![255; 9 * 9 * 9];
        for z in 2..7 {
            for y in 2..7 {
                for x in 2..7 {
                    field[x + y * 9 + z * 81] = 0;
                }
            }
        }
        field[4 + 4 * 9 + 4 * 81] = 255;
        field[1 + 9 + 3 * 81] = 0;
        fill::<9>(&mut field);
        assert!(field[4 + 4 * 9 + 4 * 81] < ISO);
        let (p, f) = surface::<9>(&field).unwrap();
        closed(&p, &f);
    }
}
