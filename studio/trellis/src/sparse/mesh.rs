use anyhow::{ensure, Result};
use std::collections::BinaryHeap;

pub struct Geometry {
    pub positions: Vec<f32>,
    pub indices: Vec<u32>,
    /// Four compact parent/slot lists for the matching texture decode.
    pub guide: Vec<Vec<u32>>,
}

const MISSING: u32 = u32::MAX;

// Pack XYZ in 3 x 10 bits. The high bit per axis is a guard so adding
// neighbour offsets at the 512 boundary can never wrap into the next axis.
const DX: u32 = 1 << 20;
const DY: u32 = 1 << 10;
const DZ: u32 = 1;
pub(crate) fn expand(coords: &[u32], guide: &[Vec<u32>]) -> Vec<u32> {
    let mut keys: Vec<_> = coords
        .chunks_exact(3)
        .map(|p| p[0] * DX + p[1] * DY + p[2])
        .collect();
    for level in guide {
        keys = level
            .iter()
            .map(|&slot| {
                keys[(slot / 8) as usize] * 2
                    + (slot & 1) * DX
                    + ((slot >> 1) & 1) * DY
                    + ((slot >> 2) & 1) * DZ
            })
            .collect();
    }
    keys
}

// Open-addressed map using one index per bucket. Compare keys directly
// in the voxel array instead of keeping a second copy of them.
pub(crate) struct Grid<'a> {
    keys: &'a [u32],
    index: Vec<u32>,
    shift: u32,
}
impl<'a> Grid<'a> {
    pub(crate) fn new(keys: &'a [u32]) -> Self {
        let size = (keys.len() * 2).next_power_of_two();
        let mut grid = Self {
            keys,
            index: vec![MISSING; size],
            shift: 32 - size.trailing_zeros(),
        };
        for (i, &key) in keys.iter().enumerate() {
            let slot = grid.find(key);
            grid.index[slot] = i as u32;
        }
        grid
    }
    fn find(&self, key: u32) -> usize {
        let mut slot = (key.wrapping_mul(2654435761) >> self.shift) as usize;
        loop {
            let row = self.index[slot];
            if row == MISSING || self.keys[row as usize] == key {
                return slot;
            }
            slot = (slot + 1) & (self.index.len() - 1);
        }
    }
    pub(crate) fn get(&self, key: u32) -> u32 {
        self.index[self.find(key)]
    }
}

/// Match the dual grid's voxel-major, axis-minor face order and diagonal
/// test. Vertex identity is preserved for decoding material attributes.
pub(super) fn extract(coords: &[u32], h: &[f32], guide: Vec<Vec<u32>>) -> Result<Geometry> {
    let keys = expand(coords, &guide);
    let n = keys.len();
    ensure!(
        n != 0 && h.len() == n * 7,
        "Incorrect dual grid feature count"
    );
    let mut positions = Vec::with_capacity(3 * n);
    let mut split = Vec::with_capacity(n);
    for (&key, p) in keys.iter().zip(h.chunks_exact(7)) {
        for (axis, d) in [DX, DY, DZ].into_iter().enumerate() {
            let offset = 2. / (1. + (-p[axis]).exp()) - 0.5;
            positions.push((((key / d) & 511) as f32 + offset) / 512. - 0.5);
        }
        split.push(if p[6] > 20. {
            p[6]
        } else {
            (1. + p[6].exp()).ln()
        });
    }
    let grid = Grid::new(&keys);
    let mut indices = Vec::with_capacity(6 * n);
    for (i, &key) in keys.iter().enumerate() {
        for (axis, (u, v)) in [(DZ, DY), (DX, DZ), (DY, DX)].into_iter().enumerate() {
            if h[i * 7 + 3 + axis] <= 0. {
                continue;
            }
            let a = i as u32;
            let b = grid.get(key + u);
            let c = grid.get(key + u + v);
            let d = grid.get(key + v);
            if b == MISSING || c == MISSING || d == MISSING {
                continue;
            }
            if split[i] * split[c as usize] > split[b as usize] * split[d as usize] {
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            } else {
                indices.extend_from_slice(&[a, b, d, d, b, c]);
            }
        }
    }
    ensure!(
        !indices.is_empty(),
        "No complete faces in the generated dual grid"
    );
    Ok(Geometry {
        positions,
        indices,
        guide,
    })
}

// Link only manifold edges. Group by smaller vertex then compare the
// other endpoint within the small set of incident edges. Linear storage.
pub(crate) fn adjacency(f: &[u32], vertices: usize) -> Vec<u32> {
    let mut head = vec![MISSING; vertices];
    let mut next = vec![MISSING; f.len()];
    let mut pair = vec![MISSING; f.len()];
    let end = |i: usize| f[i / 3 * 3 + (i + 1) % 3];
    for i in 0..f.len() {
        let node = f[i].min(end(i)) as usize;
        next[i] = head[node];
        head[node] = i as u32;
    }
    for mut h in head {
        while h != MISSING {
            let i = h as usize;
            let other = f[i].max(end(i));
            let mut prev = i;
            let mut match_id = MISSING;
            let mut manifold = true;
            while next[prev] != MISSING {
                let j = next[prev] as usize;
                if f[j].max(end(j)) == other {
                    if match_id != MISSING {
                        manifold = false;
                    }
                    match_id = j as u32;
                    next[prev] = next[j];
                } else {
                    prev = j;
                }
            }
            // Remove the matches of i from the rest of this bucket.
            h = next[i];
            if manifold && match_id != MISSING {
                pair[i] = match_id;
                pair[match_id as usize] = i as u32;
            }
        }
    }
    pair
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The decoder predicts edge crossings without orienting the quads.
/// Propagate winding over smooth edges first, then turn each component
/// outwards by signed volume. This preserves all indices and vertex colors.
pub fn orient(geo: &mut Geometry) {
    let f = &mut geo.indices;
    let p = &geo.positions;
    let nv = p.len() / 3;
    let nf = f.len() / 3;
    if nf == 0 {
        return;
    }
    let pairs = adjacency(f, nv);
    let mut center = [0.; 3];
    for pt in p.chunks_exact(3) {
        for j in 0..3 {
            center[j] += pt[j] as f64 / nv as f64;
        }
    }
    let mut normals = Vec::with_capacity(nf);
    let mut volume = Vec::with_capacity(nf);
    for face in f.chunks_exact(3) {
        let a = face[0] as usize * 3;
        let b = face[1] as usize * 3;
        let c = face[2] as usize * 3;
        let u = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
        let v = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let len = dot(n, n).sqrt();
        normals.push(if len > 0. { n.map(|x| x / len) } else { n });
        volume.push(
            (0..3)
                .map(|j| (p[a + j] as f64 - center[j]) * n[j] as f64)
                .sum::<f64>(),
        );
    }
    let mut seen = vec![false; nf];
    let mut flip = vec![false; nf];
    let mut component = Vec::new();
    let mut queue = BinaryHeap::new();
    for seed in 0..nf {
        if seen[seed] {
            continue;
        }
        component.clear();
        let mut face = seed;
        let mut total = 0.;
        loop {
            seen[face] = true;
            component.push(face);
            total += if flip[face] {
                -volume[face]
            } else {
                volume[face]
            };
            for (offset, &other) in pairs[face * 3..face * 3 + 3].iter().enumerate() {
                let h = face * 3 + offset;
                if other == MISSING {
                    continue;
                }
                let b = other as usize / 3;
                if seen[b] {
                    continue;
                }
                let similarity = dot(normals[face], normals[b]).abs();
                queue.push((similarity.to_bits(), h as u32));
            }
            let mut next = None;
            while let Some((_, h)) = queue.pop() {
                let j = pairs[h as usize] as usize;
                if seen[j / 3] {
                    continue;
                }
                flip[j / 3] = flip[h as usize / 3] ^ (f[h as usize] == f[j]);
                next = Some(j / 3);
                break;
            }
            if let Some(i) = next {
                face = i;
            } else {
                break;
            }
        }
        for &i in &component {
            if flip[i] ^ (total < 0.) {
                f.swap(3 * i + 1, 3 * i + 2);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_slots_use_x_low_bit_and_keep_parent_order() {
        let coordinates = [0, 0, 0, 31, 31, 31];
        let slots = vec![
            vec![1, 2, 4, 15],
            vec![0, 8, 16, 31],
            vec![0, 8, 16, 31],
            vec![0, 8, 16, 31],
        ];
        assert_eq!(
            expand(&coordinates, &slots),
            [DX * 8, DY * 8, DZ * 8, (DX + DY + DZ) * 511]
        );
    }

    #[test]
    fn dual_grid_matches_both_diagonals_and_all_three_axes() {
        let coords = [0, 0, 0];
        let guide = vec![(0..8).collect()];
        let mut features = vec![0.; 8 * 7];
        features[3..6].fill(1.);
        let geo = extract(&coords, &features, guide.clone()).unwrap();
        assert_eq!(
            geo.indices,
            [
                0, 4, 2, 2, 4, 6, // X edge (Z then Y)
                0, 1, 4, 4, 1, 5, // Y edge (X then Z)
                0, 2, 1, 1, 2, 3, // Z edge (Y then X)
            ]
        );
        assert_eq!(geo.positions[..3], [0.5 / 512. - 0.5; 3]);
        features[6] = 2.;
        let geo = extract(&coords, &features, guide).unwrap();
        assert_eq!(
            geo.indices,
            [0, 4, 6, 0, 6, 2, 0, 1, 5, 0, 5, 4, 0, 2, 3, 0, 3, 1]
        );
    }

    #[test]
    fn closed_cube_orients_outward_and_preserves_vertex_identity() {
        let mut features = vec![0.; 8 * 7];
        for i in 0..8 {
            features[i * 7 + 3..i * 7 + 6].fill(1.);
        }
        let mut geo = extract(&[12, 17, 19], &features, vec![(0..8).collect()]).unwrap();
        assert_eq!(geo.indices.len(), 36);
        let vertices = geo.positions.clone();
        orient(&mut geo);
        assert_eq!(geo.positions, vertices);
        let pairs = adjacency(&geo.indices, 8);
        for (h, &other) in pairs.iter().enumerate() {
            assert_ne!(other, MISSING);
            assert_ne!(geo.indices[h], geo.indices[other as usize]);
        }
        for tri in geo.indices.chunks_exact(3) {
            let point = |v: u32| [0, 1, 2].map(|j| ((v >> j) & 1) as f32 - 0.5);
            let a = point(tri[0]);
            let b = point(tri[1]);
            let c = point(tri[2]);
            assert!(
                dot(
                    a,
                    [
                        b[1] * c[2] - b[2] * c[1],
                        b[2] * c[0] - b[0] * c[2],
                        b[0] * c[1] - b[1] * c[0]
                    ]
                ) > 0.
            );
        }
    }

    #[test]
    fn adjacency_rejects_nonmanifold_edge() {
        let pairs = adjacency(&[0, 1, 2, 1, 0, 3, 1, 0, 4], 5);
        assert!(pairs.iter().all(|&e| e == MISSING));
    }
}
