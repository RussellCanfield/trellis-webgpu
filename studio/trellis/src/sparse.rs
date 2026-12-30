//! TRELLIS.2 512px structure decoder and sparse shape/material decoders.
//! The dense grid and sparse lattices share one gathered 3D convolution.
mod kernels;
mod mesh;

use crate::math::{linear, Act};
use crate::{Gpu, Tensor, Weights};
use anyhow::{ensure, Result};
use kernels::{conv, dispatch, norm, residual, Output};
pub use mesh::{orient, Geometry};

fn dense_table(gpu: &Gpu, g: usize) -> Tensor {
    let t = gpu.alloc(g * g * g * 27);
    let code = format!("const G={g}u;{}", include_str!("sparse/dense.wgsl"));
    gpu.run(&code, &[&t], dispatch(t.len.div_ceil(128)));
    t
}

fn shuffle(gpu: &Gpu, x: &Tensor, g: usize, c: usize) -> Tensor {
    let out = gpu.alloc(x.len);
    let code = format!(
        "
        const G={g}u;
        const C={c}u;
        @group(0) @binding(0) var<storage,read> src:array<f32>;
        @group(0) @binding(1) var<storage,read_write> dst:array<f32>;
        @compute @workgroup_size(128)
        fn main(@builtin(global_invocation_id) gid:vec3u){{
            let i=gid.x+gid.y*8388480u;
            if(i>=8u*G*G*G*C){{return;}}
            let r=2u*G;
            let cell=i/C;
            let x=cell/(r*r);
            let y=cell/r%r;
            let z=cell%r;
            let parent=((x/2u)*G+y/2u)*G+z/2u;
            let slot=(x%2u)*4u+(y%2u)*2u+z%2u;
            dst[i]=src[(parent*C+i%C)*8u+slot];
        }}"
    );
    gpu.run(&code, &[x, &out], dispatch(x.len.div_ceil(128)));
    out
}

fn pool(logits: &[f32]) -> Vec<u32> {
    let mut coords = Vec::new();
    for x in 0..32 {
        for y in 0..32 {
            for z in 0..32 {
                let i = (x * 64 + y) * 128 + z * 2;
                if [0, 1, 64, 65, 4096, 4097, 4160, 4161]
                    .iter()
                    .any(|&d| logits[i + d] > 0.)
                {
                    coords.extend_from_slice(&[x as u32, y as u32, z as u32]);
                }
            }
        }
    }
    coords
}

/// Token-major [4096,8] latent to 32³ occupied XYZ coordinates in torch.argwhere order.
pub async fn structure(gpu: &Gpu, w: &Weights, latent: &Tensor) -> Result<Vec<u32>> {
    ensure!(latent.len == 4096 * 8, "Expected a 16³ structure latent");
    let mut g = 16;
    let mut table = dense_table(gpu, g);
    let mut x = conv(gpu, w, latent, &table, "input_layer", Output::Plain);
    for (level, (c, blocks)) in [
        (
            512,
            &["middle_block.0", "middle_block.1", "blocks.0", "blocks.1"][..],
        ),
        (128, &["blocks.3", "blocks.4"][..]),
        (32, &["blocks.6", "blocks.7"][..]),
    ]
    .into_iter()
    .enumerate()
    {
        gpu.status(&format!("Decoding {g}³ occupancy"));
        for block in blocks {
            let a = norm(gpu, w, &x, c, Some(&format!("{block}.norm1")), 1e-5, true);
            let b = conv(gpu, w, &a, &table, &format!("{block}.conv1"), Output::Plain);
            gpu.free(&a);
            let h = norm(gpu, w, &b, c, Some(&format!("{block}.norm2")), 1e-5, true);
            gpu.free(&b);
            let y = conv(gpu, w, &h, &table, &format!("{block}.conv2"), Output::Plain);
            gpu.free(&h);
            residual(gpu, &x, &y, None);
            gpu.free(&x);
            x = y;
        }
        if level < 2 {
            let name = if level == 0 {
                "blocks.2.conv"
            } else {
                "blocks.5.conv"
            };
            let big = conv(gpu, w, &x, &table, name, Output::Plain);
            gpu.free(&x);
            gpu.free(&table);
            x = shuffle(gpu, &big, g, c / 4);
            gpu.free(&big);
            g *= 2;
            table = dense_table(gpu, g);
        }
    }
    let h = norm(gpu, w, &x, 32, Some("out_layer.0"), 1e-5, true);
    gpu.free(&x);
    let scores = conv(gpu, w, &h, &table, "out_layer.2", Output::Plain);
    gpu.free(&h);
    gpu.free(&table);
    let logits = gpu.read(&scores).await;
    gpu.free(&scores);
    ensure!(
        logits.iter().all(|x| x.is_finite()),
        "Structure decoder returned invalid logits"
    );
    let coords = pool(&logits);
    ensure!(
        !coords.is_empty(),
        "No occupied voxels in the generated structure"
    );
    Ok(coords)
}

// Only the first (32³) level uses a dense lookup. Subsequent adjacency
// follows directly from parent relationships without another spatial hash.
fn initial_table(coords: &[u32]) -> Vec<u32> {
    let mut cells = vec![u32::MAX; 32 * 32 * 32];
    let key = |x: u32, y: u32, z: u32| ((x * 32 + y) * 32 + z) as usize;
    for (i, p) in coords.chunks_exact(3).enumerate() {
        cells[key(p[0], p[1], p[2])] = i as u32;
    }
    let mut table = Vec::with_capacity(coords.len() * 9);
    for p in coords.chunks_exact(3) {
        for k in 0..27 {
            let x = (p[0] + k / 9).wrapping_sub(1);
            let y = (p[1] + k / 3 % 3).wrapping_sub(1);
            let z = (p[2] + k % 3).wrapping_sub(1);
            table.push(if x < 32 && y < 32 && z < 32 {
                cells[key(x, y, z)]
            } else {
                u32::MAX
            });
        }
    }
    table
}

fn project(gpu: &Gpu, w: &Weights, x: &Tensor, name: &str, act: Act) -> Tensor {
    let weight = w.get(&format!("{name}.weight"));
    let (c, k) = (weight.shape[0], weight.shape[1]);
    let rows = x.len / k;
    let y = gpu.alloc(rows * c);
    linear(
        gpu,
        x,
        weight,
        Some(w.get(&format!("{name}.bias"))),
        &y,
        rows,
        k,
        c,
        act,
    );
    y
}

fn mlp(gpu: &Gpu, w: &Weights, x: &Tensor, c: usize, block: &str) -> Tensor {
    // Bound the 4C hidden activation to 128 MiB. Full input and output
    // maps stay resident, only the hidden rows need to be chunked.
    let n = x.len / c;
    let chunk = (32 << 20) / (4 * c);
    let fc1 = format!("{block}.mlp.0");
    let fc2 = format!("{block}.mlp.2");
    if n <= chunk {
        let hidden = project(gpu, w, x, &fc1, Act::Silu);
        let out = project(gpu, w, &hidden, &fc2, Act::None);
        gpu.free(&hidden);
        return out;
    }
    let out = gpu.alloc(x.len);
    let tmp = gpu.alloc(chunk * c);
    let hidden = gpu.alloc(chunk * c * 4);
    for start in (0..n).step_by(chunk) {
        let rows = chunk.min(n - start);
        gpu.copy(x, start * c, &tmp, 0, rows * c);
        linear(
            gpu,
            &tmp,
            w.get(&format!("{fc1}.weight")),
            Some(w.get(&format!("{fc1}.bias"))),
            &hidden,
            rows,
            c,
            4 * c,
            Act::Silu,
        );
        linear(
            gpu,
            &hidden,
            w.get(&format!("{fc2}.weight")),
            Some(w.get(&format!("{fc2}.bias"))),
            &tmp,
            rows,
            4 * c,
            c,
            Act::None,
        );
        gpu.copy(&tmp, 0, &out, start * c, rows * c);
        gpu.submit();
    }
    gpu.free(&tmp);
    gpu.free(&hidden);
    out
}

async fn decode(
    gpu: &Gpu,
    w: &Weights,
    latent: &Tensor,
    coords: &[u32],
    guide: Option<&[Vec<u32>]>,
) -> Result<(Vec<f32>, Vec<Vec<u32>>)> {
    ensure!(
        !coords.is_empty() && coords.len().is_multiple_of(3) && coords.iter().all(|&v| v < 32),
        "Expected occupied 32³ XYZ coordinates"
    );
    let mut n = coords.len() / 3;
    ensure!(latent.len == n * 32, "Invalid sparse latent shape");
    let mut table = gpu.upload_u32(&initial_table(coords));
    let mut x = project(gpu, w, latent, "from_latent", Act::None);
    let mut levels = Vec::new();
    for (level, blocks) in [4, 16, 8, 4].into_iter().enumerate() {
        let c = 1024 >> level;
        let next = c / 2;
        let label = if guide.is_some() { "color" } else { "shape" };
        gpu.status(&format!(
            "Decoding {label} at {}³ ({n} voxels)",
            32 << level
        ));
        for block in 0..blocks {
            let name = format!("blocks.{level}.{block}");
            let a = conv(gpu, w, &x, &table, &format!("{name}.conv"), Output::Plain);
            let b = norm(gpu, w, &a, c, Some(&format!("{name}.norm")), 1e-6, false);
            gpu.free(&a);
            let y = mlp(gpu, w, &b, c, &name);
            gpu.free(&b);
            residual(gpu, &x, &y, None);
            gpu.free(&x);
            x = y;
        }
        let up = format!("blocks.{level}.{blocks}");
        // A packed index (parent*8+slot) is both the C2S gather address and
        // a compact guide for the material decoder. Slot bit 0 = x, unlike
        // pixel_shuffle_3d in the dense occupancy decoder where bit 0 = z.
        let children = if let Some(guide) = guide {
            &guide[level]
        } else {
            let logits = project(gpu, w, &x, &format!("{up}.to_subdiv"), Act::None);
            let data = gpu.read(&logits).await;
            gpu.free(&logits);
            ensure!(
                data.iter().all(|x| x.is_finite()),
                "Invalid shape logits at level {level}"
            );
            let selected: Vec<u32> = data
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| (v > 0.).then_some(i as u32))
                .collect();
            levels.push(selected);
            levels.last().unwrap()
        };
        let m = children.len();
        ensure!(m > 0, "No child voxels at level {level}");
        ensure!(
            m <= (256 << 20) / next,
            "Too many voxels ({m}) for a 1 GiB feature buffer"
        );
        let mut inverse = vec![u32::MAX; n * 8];
        for (i, &child) in children.iter().enumerate() {
            inverse[child as usize] = i as u32;
        }
        let slots = gpu.upload_u32(children);
        let mapping = gpu.upload_u32(&inverse);
        let next_table = gpu.alloc(m * 27);
        let code = format!("const N={m}u;{}", include_str!("sparse/child.wgsl"));
        gpu.run(
            &code,
            &[&table, &slots, &mapping, &next_table],
            dispatch((m * 27).div_ceil(128)),
        );

        let a = norm(gpu, w, &x, c, Some(&format!("{up}.norm1")), 1e-6, true);
        let b = conv(
            gpu,
            w,
            &a,
            &table,
            &format!("{up}.conv1"),
            Output::Subdivide(&mapping, m),
        );
        gpu.free(&mapping);
        gpu.free(&a);
        gpu.free(&table);
        table = next_table;
        let h = norm(gpu, w, &b, next, None, 1e-6, true);
        gpu.free(&b);
        let y = conv(gpu, w, &h, &table, &format!("{up}.conv2"), Output::Plain);
        gpu.free(&h);
        residual(gpu, &x, &y, Some((&slots, c, next)));
        gpu.free(&slots);
        gpu.free(&x);
        x = y;
        n = m;
        gpu.sync().await;
    }
    gpu.free(&table);
    let h = norm(gpu, w, &x, 64, None, 1e-5, false);
    gpu.free(&x);
    let out = project(gpu, w, &h, "output_layer", Act::None);
    gpu.free(&h);
    let data = gpu.read(&out).await;
    gpu.free(&out);
    ensure!(
        data.iter().all(|x| x.is_finite()),
        "Invalid sparse decoder features"
    );
    Ok((data, levels))
}

/// Geometry stays in native TRELLIS coordinates (Z up).
pub async fn shape(gpu: &Gpu, w: &Weights, latent: &Tensor, coords: &[u32]) -> Result<Geometry> {
    let (features, guide) = decode(gpu, w, latent, coords, None).await?;
    gpu.status("Building the dual grid mesh");
    mesh::extract(coords, &features, guide)
}

/// The guided decoder visits exactly the same voxels in the same order:
/// vertex i receives the base color from its own predicted material voxel i.
pub async fn texture(
    gpu: &Gpu,
    w: &Weights,
    latent: &Tensor,
    coords: &[u32],
    geo: &Geometry,
) -> Result<Vec<f32>> {
    let (features, _) = decode(gpu, w, latent, coords, Some(&geo.guide)).await?;
    ensure!(
        features.len() == geo.positions.len() * 2,
        "Texture and shape voxel counts differ"
    );
    Ok(features
        .chunks_exact(6)
        .flat_map(|p| p[..3].iter().map(|v| (v * 0.5 + 0.5).clamp(0., 1.)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn occupancy_pools_before_argwhere_in_xyz_order() {
        let mut logits = vec![-1.; 64 * 64 * 64];
        for (x, y, z) in [(63, 63, 63), (0, 0, 3), (0, 0, 2), (1, 2, 1), (5, 2, 1)] {
            logits[(x * 64 + y) * 64 + z] = 1.;
        }
        logits[0] = 0.;
        assert_eq!(pool(&logits), [0, 0, 1, 0, 1, 0, 2, 1, 0, 31, 31, 31]);
    }

    #[test]
    fn sparse_neighbours_use_z_fastest_without_wraparound() {
        let table = initial_table(&[0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 31, 31, 31]);
        assert_eq!(table[13], 0);
        assert_eq!(table[14], 1);
        assert_eq!(table[17], 2);
        assert_eq!(table[22], 3);
        assert_eq!(table[12], u32::MAX);
        assert_eq!(table[4 * 27 + 13], 4);
        assert_eq!(table[4 * 27 + 26], u32::MAX);
    }
}
