//! Grow edge-connected planar charts, pack padded rectangles and sample
//! the sparse material volume. UV (0,0) is the top left of the PNG in glTF.
use super::*;
use crate::sparse::mesh::{adjacency, Grid};
use crate::Gpu;
use anyhow::{ensure, Result};
type Uv = [f32; 2];
const SIZE: usize = 2048;

struct Chart {
    axes: [V; 2],
    lo: Uv,
    extent: Uv,
    offset: Uv,
    faces: Vec<u32>,
}
fn project(axes: [V; 2], p: V) -> Uv {
    axes.map(|v| dot(v, p))
}

fn cross(a: Uv, b: Uv, c: Uv) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

// Two positively oriented triangles overlap in area iff neither has
// an edge separating their interiors. Shared edges and points are fine.
fn overlaps(a: [Uv; 3], b: [Uv; 3]) -> bool {
    [(a, b), (b, a)].iter().all(|(t, other)| {
        (0..3).all(|k| {
            other
                .iter()
                .any(|&v| cross(t[k], t[(k + 1) % 3], v) > 1e-12)
        })
    })
}

fn charts(p: &[V], f: &[Tri]) -> Vec<Chart> {
    let adj = adjacency(f.as_flattened(), p.len());
    let mut face: Vec<_> = f.iter().map(|&t| normal(p, t)).collect();
    let mut order: Vec<_> = (0..f.len()).collect();
    order.sort_unstable_by_key(|&i| std::cmp::Reverse(dot(face[i], face[i]).to_bits()));
    face.iter_mut().for_each(|n| *n = unit(*n));
    let mut taken = vec![false; f.len()];
    let mut rejected = vec![usize::MAX; f.len()];
    let mut result = vec![];
    // Reuse a small spatial index per chart for the overlap test.
    const B: usize = 128;
    let mut bins = vec![Vec::<[Uv; 3]>::new(); B * B];
    let mut used = vec![];
    for start in order {
        if taken[start] {
            continue;
        }
        let n = face[start];
        let base = if n[2].abs() < 0.9 {
            [0., 0., 1.]
        } else {
            [1., 0., 0.]
        };
        let u = unit(normal(&[[0.; 3], base, n], [0, 1, 2]));
        let v = normal(&[[0.; 3], n, u], [0, 1, 2]);
        let axes = [u, v];
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        let mut faces = vec![];
        let mut queue = vec![start];
        let mut head = 0;
        while head < queue.len() {
            let i = queue[head];
            head += 1;
            if taken[i] || rejected[i] == start || dot(face[i], n) < 0.48 {
                continue;
            }
            rejected[i] = start;
            let tri = f[i].map(|j| project(axes, p[j as usize]));
            let [xs, ys] = [0, 1].map(|k| {
                let a = tri.map(|v| (((v[k] + 1.) * (B / 2) as f32) as usize).min(B - 1));
                *a.iter().min().unwrap()..=*a.iter().max().unwrap()
            });
            let cells = ys.flat_map(|y| xs.clone().map(move |x| y * B + x));
            if cells
                .clone()
                .any(|b| bins[b].iter().any(|&other| overlaps(tri, other)))
            {
                continue;
            }
            for b in cells {
                if bins[b].is_empty() {
                    used.push(b);
                }
                bins[b].push(tri);
            }
            for point in tri {
                for k in 0..2 {
                    lo[k] = lo[k].min(point[k]);
                    hi[k] = hi[k].max(point[k]);
                }
            }
            taken[i] = true;
            faces.push(i as u32);
            for &j in &adj[3 * i..3 * i + 3] {
                if j != u32::MAX && !taken[j as usize / 3] {
                    queue.push(j as usize / 3);
                }
            }
        }
        for b in used.drain(..) {
            bins[b].clear();
        }
        if !faces.is_empty() {
            let mut chart = Chart {
                axes,
                lo,
                extent: [0, 1].map(|k| hi[k] - lo[k]),
                offset: [0.; 2],
                faces,
            };
            // Rotate tall rectangles for shelf packing, maintaining winding.
            if chart.extent[1] > chart.extent[0] {
                chart.extent.swap(0, 1);
                chart.axes = [v, u.map(|x| -x)];
                chart.lo = [lo[1], -hi[0]];
            }
            result.push(chart);
        }
    }
    result.sort_unstable_by(|a, b| b.extent[1].total_cmp(&a.extent[1]));
    result
}

fn pack(charts: &mut [Chart], scale: f32, pad: usize) -> bool {
    let (mut x, mut y, mut row) = (0, 0, 0);
    for c in charts {
        let [w, h] = c.extent.map(|d| (d * scale).ceil() as usize + 2 * pad + 1);
        if x + w > SIZE {
            y += row;
            x = 0;
            row = 0;
        }
        if w > SIZE || y + h > SIZE {
            return false;
        }
        c.offset = [x, y].map(|a| (a + pad) as f32 + 0.5);
        row = row.max(h);
        x += w;
    }
    true
}

fn unwrap(p: &[V], f: &[Tri]) -> Result<(Vec<u32>, Vec<Tri>, Vec<Uv>)> {
    let mut charts = charts(p, f);
    ensure!(
        charts.iter().map(|c| c.faces.len()).sum::<usize>() == f.len(),
        "Degenerate surface during UV layout"
    );
    let pad = (0..=3)
        .rev()
        .find(|&pad| pack(&mut charts, 256., pad))
        .unwrap_or(0);
    let (mut lo, mut hi) = (0., 32768.);
    for _ in 0..18 {
        let mid = (lo + hi) * 0.5;
        if pack(&mut charts, mid, pad) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    ensure!(
        lo > 0. && pack(&mut charts, lo, pad),
        "Too many UV charts. Choose a lower triangle target."
    );
    let mut map = vec![u32::MAX; p.len()];
    let (mut source, mut faces, mut uv) = (vec![], vec![], vec![]);
    for chart in charts {
        let first = source.len() as u32;
        for i in chart.faces {
            faces.push(f[i as usize].map(|j| {
                let id = &mut map[j as usize];
                if *id == u32::MAX || *id < first {
                    *id = source.len() as u32;
                    source.push(j);
                    let xy = project(chart.axes, p[j as usize]);
                    uv.push([0, 1].map(|k| chart.offset[k] + (xy[k] - chart.lo[k]) * lo));
                }
                *id
            }));
        }
    }
    Ok((source, faces, uv))
}

// Index original triangle centroids by two-voxel cells. Project the
// remeshed sample back to a nearby original triangle before interpolation.
struct Source<'a> {
    p: Vec<V>,
    f: &'a [Tri],
    head: Vec<u32>,
    next: Vec<u32>,
    grid: Grid<'a>,
    attrs: &'a [[f32; 6]],
}
fn cell(v: V) -> [i32; 3] {
    v.map(|x| ((x * 0.5).floor() as i32).clamp(0, 255))
}
fn bucket([x, y, z]: [i32; 3]) -> usize {
    (x * 65536 + y * 256 + z) as usize
}
impl<'a> Source<'a> {
    fn new(p: &[V], f: &'a [Tri], keys: &'a [u32], attrs: &'a [[f32; 6]]) -> Self {
        let p: Vec<_> = p.iter().map(|v| v.map(|x| (x + 0.5) * 512.)).collect();
        let mut head = vec![u32::MAX; 256 * 256 * 256];
        let mut next = Vec::with_capacity(f.len());
        for (i, t) in f.iter().enumerate() {
            let mut mid = [0.; 3];
            for &j in t {
                add(&mut mid, p[j as usize], 1. / 3.);
            }
            next.push(std::mem::replace(&mut head[bucket(cell(mid))], i as u32));
        }
        Self {
            p,
            f,
            head,
            next,
            grid: Grid::new(keys),
            attrs,
        }
    }
    // Only query covered texels. The WGSL pass removes most candidate
    // triangles. Re-evaluate the winner in WASM for consistent f32 weights.
    async fn project(&self, gpu: &Gpu, queries: &[V]) -> Vec<u32> {
        let buffers = [
            gpu.upload(self.p.as_flattened()),
            gpu.upload_u32(self.f.as_flattened()),
            gpu.upload_u32(&self.head),
            gpu.upload_u32(&self.next),
            gpu.upload(queries.as_flattened()),
            gpu.alloc(queries.len() * 2),
        ];
        gpu.run(
            include_str!("project.wgsl"),
            &buffers.each_ref(),
            [queries.len().div_ceil(128), 1, 1],
        );
        let hits = gpu.read_u32(&buffers[5]).await;
        for b in buffers {
            gpu.free(&b);
        }
        hits
    }

    fn resolve(&self, p: V, winner: u32, mut mask: u32) -> V {
        let hit = |i: u32| repair::closest(self.f[i as usize].map(|j| self.p[j as usize]), p);
        if mask == 0 {
            return if winner == u32::MAX { p } else { hit(winner).1 };
        }
        let center = cell(p);
        let mut best = (16., p);
        while mask != 0 {
            let k = mask.trailing_zeros() as i32;
            mask &= mask - 1;
            let offset = [k / 9, (k / 3) % 3, k % 3];
            let xyz = [0, 1, 2].map(|j| center[j] + offset[j] - 1);
            let mut i = self.head[bucket(xyz)];
            while i != u32::MAX {
                let candidate = hit(i);
                if candidate.0 < best.0 {
                    best = candidate;
                }
                i = self.next[i as usize];
            }
        }
        best.1
    }
}
fn sample(grid: &Grid, attrs: &[[f32; 6]], p: V) -> [u8; 6] {
    let q = p.map(|v| v - 0.5);
    let base = q.map(|v| v.floor() as i32);
    let mut sum = [0.; 6];
    let mut weight = 0.;
    let lookup = |[x, y, z]: [i32; 3]| {
        if (x | y | z) as u32 >= 512 {
            return None;
        }
        attrs.get(grid.get((x << 20 | y << 10 | z) as u32) as usize)
    };
    for i in 0..8 {
        let xyz = [0, 1, 2].map(|k| base[k] + ((i >> k) & 1));
        if let Some(row) = lookup(xyz) {
            let w = (0..3)
                .map(|k| 1. - (q[k] - xyz[k] as f32).abs())
                .product::<f32>();
            for k in 0..6 {
                sum[k] += w * row[k];
            }
            weight += w;
        }
    }
    let quantize = |a: [f32; 6]| a.map(|x| (255. * x + 0.5) as u8);
    if weight > 1e-6 {
        return quantize(sum.map(|v| v / weight));
    }
    let [xs, ys, zs] = p.map(|v| v.floor() as i32 - 3..=v.floor() as i32 + 3);
    let mut best = f32::INFINITY;
    for x in xs {
        for y in ys.clone() {
            for z in zs.clone() {
                let xyz = [x, y, z];
                if let Some(row) = lookup(xyz) {
                    let d = sub(q, xyz.map(|k| k as f32));
                    if dot(d, d) < best {
                        best = dot(d, d);
                        sum = *row;
                    }
                }
            }
        }
    }
    quantize(sum)
}

// Each texel keeps the nearest point in the projected triangle, including
// a conservative fringe so a subpixel chart still gets a material sample.
async fn raster(
    gpu: &Gpu,
    p: &[V],
    f: &[Tri],
    uv: &[Uv],
    source: &Source<'_>,
) -> (Vec<u8>, Vec<u8>) {
    let mut at = vec![[0.; 3]; SIZE * SIZE];
    let mut dist = vec![0.57; SIZE * SIZE];
    for t in f {
        let tri = t.map(|i| uv[i as usize]);
        let [a, b, c] = tri;
        let area = cross(a, b, c);
        if area <= 0. {
            continue;
        }
        let [xs, ys] = [0, 1].map(|k| {
            let lo = (a[k].min(b[k]).min(c[k]) - 1.25).ceil() as usize;
            let hi = (a[k].max(b[k]).max(c[k]) + 0.25) as usize;
            lo..=hi.min(SIZE - 1)
        });
        for y in ys {
            for x in xs.clone() {
                let i = y * SIZE + x;
                if dist[i] == 0. {
                    continue;
                }
                let q = [x as f32 + 0.5, y as f32 + 0.5];
                let mut w = [cross(b, c, q), cross(c, a, q), cross(a, b, q)].map(|v| v / area);
                let mut d = 0.;
                if w.iter().any(|&v| v < 0.) {
                    d = dist[i];
                    for k in 0..3 {
                        let j = (k + 1) % 3;
                        let e = [0, 1].map(|s| tri[j][s] - tri[k][s]);
                        let r = [0, 1].map(|s| q[s] - tri[k][s]);
                        let u = ((e[0] * r[0] + e[1] * r[1]) / (e[0] * e[0] + e[1] * e[1]))
                            .clamp(0., 1.);
                        let [dx, dy] = [0, 1].map(|s| r[s] - u * e[s]);
                        if dx * dx + dy * dy < d {
                            d = dx * dx + dy * dy;
                            w = [0.; 3];
                            w[k] = 1. - u;
                            w[j] = u;
                        }
                    }
                }
                if d < dist[i] {
                    dist[i] = d;
                    at[i] = [0.; 3];
                    for k in 0..3 {
                        add(&mut at[i], p[t[k] as usize], w[k]);
                    }
                }
            }
        }
    }
    let mut queue = Vec::new();
    let mut queries = Vec::new();
    for (i, &d) in dist.iter().enumerate() {
        if d < 0.57 {
            queries.push(at[i].map(|x| (x + 0.5) * 512.));
            queue.push(i as u32);
        }
    }
    drop(at);
    gpu.status("Projecting texels on WebGPU");
    let hits = source.project(gpu, &queries).await;
    gpu.status("Sampling and padding material maps");
    let mut color = vec![[0u8; 4]; SIZE * SIZE];
    let mut mr = vec![[0, 0, 0, 255u8]; SIZE * SIZE];
    for ((&i, p), pair) in queue.iter().zip(queries).zip(hits.chunks_exact(2)) {
        let q = source.resolve(p, pair[0], pair[1]);
        let [r, g, b, m, rough, a] = sample(&source.grid, source.attrs, q);
        color[i as usize] = [r, g, b, a];
        mr[i as usize] = [0, rough, m, 255];
    }
    let mut from = 0;
    for _ in 0..8 {
        let end = queue.len();
        for k in from..end {
            let i = queue[k] as usize;
            for j in [i.wrapping_sub(SIZE), i + SIZE, i.wrapping_sub(1), i + 1] {
                if j < SIZE * SIZE && (i % SIZE).abs_diff(j % SIZE) <= 1 && dist[j] == 0.57 {
                    dist[j] = 0.;
                    color[j] = color[i];
                    mr[j] = mr[i];
                    queue.push(j as u32);
                }
            }
        }
        from = end;
    }
    (color.into_flattened(), mr.into_flattened())
}

pub(crate) async fn bake(
    p: &[V],
    f: &[Tri],
    raw: &crate::sparse::Geometry,
    keys: &[u32],
    attrs: &[f32],
    gpu: &Gpu,
) -> Result<crate::Model> {
    gpu.status("Unwrapping UV atlas");
    let (ids, faces, mut uv) = unwrap(p, f)?;
    let n = normals(p, f);
    let positions: Vec<_> = ids.iter().map(|&i| p[i as usize]).collect();
    let normals: Vec<_> = ids.iter().map(|&i| n[i as usize]).collect();
    gpu.status("Baking 2048 px PBR maps");
    let source = Source::new(
        bytemuck::cast_slice(&raw.positions),
        bytemuck::cast_slice(&raw.indices),
        keys,
        bytemuck::cast_slice(attrs),
    );
    let (base_color, metallic_roughness) = raster(gpu, &positions, &faces, &uv, &source).await;
    for v in uv.iter_mut().flatten() {
        *v /= SIZE as f32;
    }
    Ok(crate::Model {
        positions: positions.into_flattened(),
        indices: faces.into_flattened(),
        normals: normals.into_flattened(),
        uv: uv.into_flattened(),
        base_color,
        metallic_roughness,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn material_interpolates_six_channels_and_falls_back_at_edge() {
        let grid = Grid::new(&[0, 1]);
        let rows = [[1., 0., 0., 1., 0.5, 1.], [0., 1., 0., 0., 0., 1.]];
        assert_eq!(
            sample(&grid, &rows, [0.5, 0.5, 1.]),
            [128, 128, 0, 128, 64, 255]
        );
        assert_eq!(
            sample(&grid, &rows, [-0.1, 0.5, 0.5]),
            [255, 0, 0, 255, 128, 255]
        );
        assert_eq!(sample(&grid, &rows, [0., 0., 3.]), [0, 255, 0, 0, 0, 255]);
    }
    #[test]
    fn folded_surface_splits_into_nonoverlapping_charts() {
        let p = [[0., 0., 0.], [0.2, 0., 0.], [0., 0.2, 0.], [0., 0., 0.2]];
        let f = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let (ids, faces, uv) = unwrap(&p, &f).unwrap();
        assert!(ids.len() > p.len());
        assert_eq!(f.len(), faces.len());
        assert!(uv.iter().flatten().all(|v| *v > 0. && *v < SIZE as f32));
        for (i, t) in faces.iter().enumerate() {
            let [a, b, c] = t.map(|j| uv[j as usize]);
            assert!(cross(a, b, c) > 0.);
            assert!(f.contains(&t.map(|j| ids[j as usize])));
            for other in &faces[..i] {
                assert!(!overlaps([a, b, c], other.map(|j| uv[j as usize])));
            }
        }
    }
}

#[cfg(all(feature = "diagnostics", not(feature = "native")))]
#[wasm_bindgen::prelude::wasm_bindgen]
pub async fn validate_projection(host: crate::gpu::Host) -> f32 {
    let gpu = Gpu(host);
    let input = [
        [0., 0., 0.],
        [2., 0., 0.],
        [0., 2., 0.],
        [2., 2., 0.],
        [1., 1., 1.],
        [1., 1., 1.],
        [2., 1., 1.],
        [511., 510., 511.],
        [511., 511., 511.],
        [510., 511., 511.],
    ]
    .map(|p| p.map(|x| x / 512. - 0.5));
    let f = [[0, 1, 2], [1, 3, 2], [4, 5, 6], [7, 8, 9]];
    let source = Source::new(&input, &f, &[0], &[[0.; 6]]);
    let mut queries = vec![
        [1., 1., 0.25],
        [511., 511., 512.],
        [-0.1, 0., 0.],
        [29., 29., 29.],
    ];
    for i in 0..512 {
        queries.push([0, 3, 6].map(|k| ((i >> k) & 7) as f32 * 0.375));
    }
    let hits = source.project(&gpu, &queries).await;
    let mut error = 0f32;
    for (p, pair) in queries.into_iter().zip(hits.chunks_exact(2)) {
        let center = cell(p);
        let mut all = 0u32;
        for k in 0..27 {
            let delta = [k / 9, (k / 3) % 3, k % 3];
            if (0..3).all(|i| (0..256).contains(&(center[i] + delta[i] - 1))) {
                all |= 1 << k;
            }
        }
        let expected = source.resolve(p, u32::MAX, all);
        let actual = source.resolve(p, pair[0], pair[1]);
        let d = sub(expected, actual);
        error = error.max(dot(d, d).sqrt());
    }
    error
}
