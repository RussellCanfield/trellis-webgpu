use super::ops::{normalize, project, residual, Norm, Scratch};
use crate::math::{attention, linear, Act};
use crate::{Gpu, Tensor, Weights};
use anyhow::{ensure, Result};

const C: usize = 1024;
const PATCHES: usize = 32 * 32;
pub(super) const TOKENS: usize = PATCHES + 5;

/// timm ViT-L/16, as in upstream DinoV3Extractor.cs. Input is a black-backed,
/// tightly cropped 512-square RGB image, ImageNet normalized, channels first.
pub async fn dino(gpu: &Gpu, w: &Weights, image: &[f32]) -> Result<Tensor> {
    ensure!(
        image.len() == 3 * 512 * 512,
        "Expected a 512×512 RGB tensor"
    );
    ensure!(
        w.has("blocks.23.attn.q_bias") && w.has("reg_token"),
        "Expected a timm DINOv3 ViT-L/16 QKVB checkpoint"
    );
    let mut scratch = Scratch::new(gpu);

    // Convert CHW into nonoverlapping 16×16 patches for the stride-16 projection.
    let mut patches = Vec::with_capacity(image.len());
    for py in 0..32 {
        for px in 0..32 {
            for c in 0..3 {
                for y in 0..16 {
                    let i = (c * 512 + py * 16 + y) * 512 + px * 16;
                    patches.extend_from_slice(&image[i..i + 16]);
                }
            }
        }
    }
    let inputs = scratch.upload(&patches);
    let h = scratch.alloc(TOKENS * C);
    let hn = scratch.alloc(TOKENS * C);
    let qkv = scratch.alloc(TOKENS * 3 * C);
    let qkv_bias = scratch.upload(&vec![0.; 3 * C]);
    let attn = scratch.alloc(TOKENS * C);
    let proj = scratch.alloc(TOKENS * C);
    let mlp = scratch.alloc(TOKENS * 4 * C);
    project(
        gpu,
        w,
        "patch_embed.proj",
        &inputs,
        &proj,
        PATCHES,
        Act::None,
    );
    gpu.copy(w.get("cls_token"), 0, &h, 0, C);
    gpu.copy(w.get("reg_token"), 0, &h, C, 4 * C);
    gpu.copy(&proj, 0, &h, 5 * C, PATCHES * C);

    let mut table = Vec::with_capacity(PATCHES * 64);
    for p in 0..PATCHES {
        for d in 0..32 {
            let index = if d < 16 { p / 32 } else { p % 32 };
            let coord = (index as f32 + 0.5) / 16.0 - 1.0;
            let angle = std::f32::consts::TAU * coord / 100f32.powf((d % 16) as f32 / 16.0);
            table.extend([angle.cos(), angle.sin()]);
        }
    }
    let phases = scratch.upload(&table);
    for b in 0..24 {
        let get = |key: &str| w.get(&format!("blocks.{b}.{key}"));
        let layer =
            |name: &str| Norm::Affine(get(&format!("{name}.weight")), get(&format!("{name}.bias")));
        normalize(gpu, &h, &hn, TOKENS, C, layer("norm1"));
        // The key projection is bias-free. Only Q and V change between blocks.
        gpu.copy(get("attn.q_bias"), 0, &qkv_bias, 0, C);
        gpu.copy(get("attn.v_bias"), 0, &qkv_bias, 2 * C, C);
        linear(
            gpu,
            &hn,
            get("attn.qkv.weight"),
            Some(&qkv_bias),
            &qkv,
            TOKENS,
            C,
            3 * C,
            Act::None,
        );
        // DINO rotates the two halves of each head and skips cls + four registers.
        gpu.run(
            "
            @group(0) @binding(0) var<storage,read_write> qkv: array<f32>;
            @group(0) @binding(1) var<storage,read> phases: array<vec2f>;
            @compute @workgroup_size(128)
            fn main(@builtin(global_invocation_id) i:vec3u) {
                let d = i.x % 32u;
                let j = (i.y + 5u)*3072u + (i.x/32u)*64u + d;
                let xy = vec2f(qkv[j],qkv[j+32u]);
                let cs = phases[i.y*32u+d];
                qkv[j] = xy.x * cs.x - xy.y * cs.y;
                qkv[j+32u] = xy.y * cs.x + xy.x * cs.y;
            }",
            &[&qkv, &phases],
            [8, PATCHES, 1],
        );
        attention(
            gpu,
            &qkv,
            3 * C,
            0,
            &qkv,
            3 * C,
            C,
            2 * C,
            &attn,
            TOKENS,
            TOKENS,
            16,
            64,
        );
        project(
            gpu,
            w,
            &format!("blocks.{b}.attn.proj"),
            &attn,
            &proj,
            TOKENS,
            Act::None,
        );
        residual(gpu, &h, &proj, TOKENS, C, Some((get("gamma_1"), 0)));
        normalize(gpu, &h, &hn, TOKENS, C, layer("norm2"));
        project(
            gpu,
            w,
            &format!("blocks.{b}.mlp.fc1"),
            &hn,
            &mlp,
            TOKENS,
            Act::Gelu,
        );
        project(
            gpu,
            w,
            &format!("blocks.{b}.mlp.fc2"),
            &mlp,
            &proj,
            TOKENS,
            Act::None,
        );
        residual(gpu, &h, &proj, TOKENS, C, Some((get("gamma_2"), 0)));
        gpu.submit();
    }
    // TRELLIS consumes a parameter-free final LN, not the checkpoint's norm.
    let features = gpu.alloc(TOKENS * C);
    normalize(gpu, &h, &features, TOKENS, C, Norm::Plain);
    gpu.sync().await;
    Ok(features)
}
