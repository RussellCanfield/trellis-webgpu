//! TRELLIS.2 512 feature extraction and flow sampling, ported from the
//! SpawnDev.ILGPU.ML Trellis2/DinoV3Extractor, FlowDiT and FlowSampler stages.
//! Only timesteps, seed noise and small rotary tables start on the host.
mod dino;
mod ops;
mod schedule;

use crate::math::{attention, linear_into, Act, Store};
use crate::{Gpu, Tensor, Weights};
use anyhow::{bail, ensure, Result};
pub use dino::dino;
use dino::TOKENS;
use ops::{normalize, project, Norm, Scratch};
use schedule::{embeddings, noise, phases, Pipeline, Stats, Step};

const C: usize = 1536;
const H: usize = 12;
const HEAD: usize = 128;
const BLOCKS: usize = 30;
const MLP: usize = 8192;

fn head_norm(
    g: &Gpu,
    data: &Tensor,
    gamma: &Tensor,
    phases: &Tensor,
    n: usize,
    stride: usize,
    offset: usize,
) {
    let shader = format!(
        "const STRIDE={}u; const OFFSET={}u;\n{}",
        stride / 2,
        offset / 2,
        include_str!("flow/head.wgsl")
    );
    g.run(&shader, &[data, gamma, phases], [n, H, 1]);
}

/// Precompute all timesteps in one small batch. A given pair of positive
/// and negative model calls uses exactly the same time embedding.
fn time_table(g: &Gpu, w: &Weights, steps: &[Step], scratch: &mut Scratch<'_>) -> Tensor {
    let n = steps.len();
    let freq = scratch.upload(&embeddings(steps));
    let hidden = scratch.alloc(n * C);
    let embedding = scratch.alloc(n * C);
    let modulation = scratch.alloc(n * 6 * C);
    project(g, w, "t_embedder.mlp.0", &freq, &hidden, n, Act::Silu);
    project(g, w, "t_embedder.mlp.2", &hidden, &embedding, n, Act::Silu);
    project(
        g,
        w,
        "adaLN_modulation.1",
        &embedding,
        &modulation,
        n,
        Act::None,
    );
    modulation
}

struct Conditioning {
    kv: Tensor,
    unconditional: Option<Tensor>,
}

/// The image and the key/value projections do not depend on the step.
/// For all-zero conditioning every value row is the V bias. A softmax
/// weighted average of identical rows is that same bias for any queries,
/// so the unconditional branch reduces to one projected vector per block.
fn prepare_conditioning(
    g: &Gpu,
    w: &Weights,
    cond: &Tensor,
    identity: &Tensor,
    guided: bool,
    scratch: &mut Scratch<'_>,
) -> Vec<Conditioning> {
    let v = scratch.alloc(C);
    (0..BLOCKS)
        .map(|b| {
            let name = format!("blocks.{b}.cross_attn");
            let kv = scratch.alloc(TOKENS * 2 * C);
            project(g, w, &format!("{name}.to_kv"), cond, &kv, TOKENS, Act::None);
            head_norm(
                g,
                &kv,
                w.get(&format!("{name}.k_rms_norm.gamma")),
                identity,
                TOKENS,
                2 * C,
                0,
            );
            let unconditional = guided.then(|| {
                let out = scratch.alloc(C);
                g.copy(w.get(&format!("{name}.to_kv.bias")), C, &v, 0, C);
                project(g, w, &format!("{name}.to_out"), &v, &out, 1, Act::None);
                out
            });
            if b % 4 == 3 {
                g.submit();
            }
            Conditioning { kv, unconditional }
        })
        .collect()
}

struct Transformer<'a> {
    g: &'a Gpu,
    w: &'a Weights,
    n: usize,
    cond: Vec<Conditioning>,
    phases: Tensor,
    identity: Tensor,
    h: Tensor,
    norm: Tensor,
    qkv: Tensor,
    attn: Tensor,
    mlp: Tensor,
    modulation: Tensor,
}

// Image conditioning first enters at block zero's cross-attention.
// A guided step shares everything up to that point between predictions.
enum Branch<'a> {
    Image {
        input: &'a Tensor,
        save: Option<&'a Tensor>,
    },
    Unconditional {
        saved: &'a Tensor,
    },
}

impl Transformer<'_> {
    fn predict(&self, time: &Tensor, branch: Branch<'_>, out: &Tensor) {
        let Self {
            g,
            w,
            norm,
            qkv,
            attn,
            mlp,
            modulation,
            ..
        } = self;
        let n = self.n;
        let h = match branch {
            Branch::Image { input, .. } => {
                project(g, w, "input_layer", input, &self.h, n, Act::None);
                &self.h
            }
            Branch::Unconditional { saved } => saved,
        };
        for (b, context) in self.cond.iter().enumerate() {
            let name = |s: &str| format!("blocks.{b}.{s}");
            let get = |s: &str| w.get(&name(s));
            let add_projection = |layer: &str, src: &Tensor, store: Store| {
                let weight = get(&format!("{layer}.weight"));
                let bias = get(&format!("{layer}.bias"));
                linear_into(
                    g,
                    src,
                    weight,
                    Some(bias),
                    h,
                    n,
                    weight.len / C,
                    C,
                    Act::None,
                    store,
                );
            };
            // [shift,scale,gate] for attention, followed by the MLP triple.
            g.run(
                "
                @group(0) @binding(0) var<storage,read> time:array<vec4f>;
                @group(0) @binding(1) var<storage,read> offset:array<vec4f>;
                @group(0) @binding(2) var<storage,read_write> dst:array<vec4f>;
                @compute @workgroup_size(128)
                fn main(@builtin(global_invocation_id) i:vec3u) {
                    dst[i.x] = time[i.x] + offset[i.x];
                }",
                &[time, get("modulation"), modulation],
                [6 * C / 512, 1, 1],
            );
            if b != 0 || matches!(branch, Branch::Image { .. }) {
                normalize(g, h, norm, n, C, Norm::Adaptive(modulation, 0));
                project(g, w, &name("self_attn.to_qkv"), norm, qkv, n, Act::None);
                head_norm(
                    g,
                    qkv,
                    get("self_attn.q_rms_norm.gamma"),
                    &self.phases,
                    n,
                    3 * C,
                    0,
                );
                head_norm(
                    g,
                    qkv,
                    get("self_attn.k_rms_norm.gamma"),
                    &self.phases,
                    n,
                    3 * C,
                    C,
                );
                attention(g, qkv, 3 * C, 0, qkv, 3 * C, C, 2 * C, attn, n, n, H, HEAD);
                add_projection("self_attn.to_out", attn, Store::Gated(modulation, 2));
                if b == 0 {
                    if let Branch::Image {
                        save: Some(saved), ..
                    } = branch
                    {
                        g.copy(h, 0, saved, 0, n * C);
                    }
                }
            }
            if matches!(branch, Branch::Image { .. }) {
                normalize(
                    g,
                    h,
                    norm,
                    n,
                    C,
                    Norm::Affine(get("norm2.weight"), get("norm2.bias")),
                );
                // Q reuses the start of the self-attention workspace.
                project(g, w, &name("cross_attn.to_q"), norm, qkv, n, Act::None);
                head_norm(
                    g,
                    qkv,
                    get("cross_attn.q_rms_norm.gamma"),
                    &self.identity,
                    n,
                    C,
                    0,
                );
                attention(
                    g,
                    qkv,
                    C,
                    0,
                    &context.kv,
                    2 * C,
                    0,
                    C,
                    attn,
                    n,
                    TOKENS,
                    H,
                    HEAD,
                );
                add_projection("cross_attn.to_out", attn, Store::Add);
            } else {
                g.run(
                    "
                    @group(0) @binding(0) var<storage,read_write> h:array<vec4f>;
                    @group(0) @binding(1) var<storage,read> v:array<vec4f>;
                    @compute @workgroup_size(128)
                    fn main(@builtin(global_invocation_id) i:vec3u) {
                        h[i.y*384u+i.x] += v[i.x];
                    }",
                    &[h, context.unconditional.as_ref().unwrap()],
                    [C / 512, n, 1],
                );
            }

            normalize(g, h, norm, n, C, Norm::Adaptive(modulation, 3));
            project(g, w, &name("mlp.mlp.0"), norm, mlp, n, Act::GeluTanh);
            add_projection("mlp.mlp.2", mlp, Store::Gated(modulation, 5));
            g.submit();
        }
        normalize(g, h, norm, n, C, Norm::Plain);
        project(g, w, "out_layer", norm, out, n, Act::None);
    }
}

fn affine(
    g: &Gpu,
    src: &Tensor,
    dst: &Tensor,
    stats: &Stats,
    invert: bool,
    scratch: &mut Scratch<'_>,
) {
    let mean = scratch.upload(&stats.mean);
    let std = scratch.upload(&stats.std);
    let expr = if invert {
        "(x[j] - mean[i.x]) / stddev[i.x]"
    } else {
        "x[j] * stddev[i.x] + mean[i.x]"
    };
    let shader = format!(
        "
        @group(0) @binding(0) var<storage,read> x:array<f32>;
        @group(0) @binding(1) var<storage,read> mean:array<f32>;
        @group(0) @binding(2) var<storage,read> stddev:array<f32>;
        @group(0) @binding(3) var<storage,read_write> y:array<f32>;
        @compute @workgroup_size(32)
        fn main(@builtin(global_invocation_id) i:vec3u) {{
            let j=i.y*32u+i.x;
            y[j]={expr};
        }}"
    );
    g.run(&shader, &[src, &mean, &std, dst], [1, src.len / 32, 1]);
}

/// Structure takes 16³ coordinates in ijk order. All latent tensors are
/// token-major. Shape and texture outputs are denormalized for the decoders.
#[allow(clippy::too_many_arguments)]
pub async fn sample(
    gpu: &Gpu,
    w: &Weights,
    cond: &Tensor,
    coords: &[u32],
    shape: Option<&Tensor>,
    mode: &str,
    seed: u32,
    steps: usize,
) -> Result<Tensor> {
    sample_with_work(gpu, w, cond, coords, shape, mode, seed, steps, || Ok(())).await
}

// The callback can run independent CPU work while the GPU executes each
// submitted step. It must not access in-flight buffers or await the queue.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn sample_with_work(
    gpu: &Gpu,
    w: &Weights,
    cond: &Tensor,
    coords: &[u32],
    shape: Option<&Tensor>,
    mode: &str,
    seed: u32,
    steps: usize,
    mut work: impl FnMut() -> Result<()>,
) -> Result<Tensor> {
    let config: Pipeline = serde_json::from_str(include_str!("pipeline.json"))?;
    let cfg = config.args;
    let (stage, label, c, opts, stats) = match mode {
        "ss" => (1, "Structure", 8, &cfg.sparse_structure_sampler, None),
        "shape" => (
            2,
            "Shape",
            32,
            &cfg.shape_slat_sampler,
            Some(&cfg.shape_slat_normalization),
        ),
        "tex" => (
            3,
            "Texture",
            32,
            &cfg.tex_slat_sampler,
            Some(&cfg.tex_slat_normalization),
        ),
        _ => bail!("Unknown TRELLIS flow stage {mode}"),
    };
    let n = coords.len() / 3;
    ensure!(
        n > 0 && n <= 32768 && coords.len().is_multiple_of(3) && coords.iter().all(|&v| v < 32),
        "Invalid {label} voxel coordinates"
    );
    ensure!(stage != 1 || n == 4096, "Expected 4096 structure cells");
    ensure!(
        cond.len == TOKENS * 1024 && (1..=1000).contains(&steps),
        "Invalid image features or sampler steps"
    );
    ensure!(
        shape.map(|v| v.len) == (stage == 3).then_some(n * 32),
        "Texture flow requires a matching shape latent"
    );
    ensure!(
        w.has("blocks.29.modulation")
            && w.get("out_layer.bias").len == c
            && w.get("input_layer.weight").len == C * if stage == 3 { 64 } else { c },
        "Wrong {label} flow checkpoint"
    );

    let schedule = opts.steps(steps);
    let count = n * c;
    let mut scratch = Scratch::new(gpu);
    let times = time_table(gpu, w, &schedule, &mut scratch);
    let time = scratch.alloc(6 * C);
    let coeff = scratch.alloc(5);
    let coeffs = scratch.upload(
        &schedule
            .iter()
            .flat_map(|s| s.coefficients)
            .collect::<Vec<_>>(),
    );
    let partials = scratch.alloc(256 * 4);
    let ratio = scratch.alloc(1);
    let identity = scratch.upload(&[1., 0.].repeat(n.max(TOKENS) * HEAD / 2));
    let guided = schedule.iter().any(|s| s.guided);
    let shared = guided.then(|| scratch.alloc(n * C));
    let model = Transformer {
        g: gpu,
        w,
        n,
        cond: prepare_conditioning(gpu, w, cond, &identity, guided, &mut scratch),
        phases: scratch.upload(&phases(coords)),
        identity,
        h: scratch.alloc(n * C),
        norm: scratch.alloc(n * C),
        qkv: scratch.alloc(n * 3 * C),
        attn: scratch.alloc(n * C),
        mlp: scratch.alloc(n * MLP),
        modulation: scratch.alloc(6 * C),
    };
    let x = gpu.upload(&noise(seed, stage, n, c));
    let positive = scratch.alloc(count);
    let negative = scratch.alloc(count);
    let texture = shape.map(|lat| {
        let normalized = scratch.alloc(count);
        affine(
            gpu,
            lat,
            &normalized,
            &cfg.shape_slat_normalization,
            true,
            &mut scratch,
        );
        (normalized, scratch.alloc(2 * count))
    });
    for (i, step) in schedule.iter().enumerate() {
        gpu.status(&format!("{label} · step {} of {steps}", i + 1));
        gpu.copy(&times, i * 6 * C, &time, 0, 6 * C);
        gpu.copy(&coeffs, i * 5, &coeff, 0, 5);
        let input = if let Some((shape_latent, concat)) = &texture {
            gpu.run(
                "
                @group(0) @binding(0) var<storage,read> x:array<f32>;
                @group(0) @binding(1) var<storage,read> shape:array<f32>;
                @group(0) @binding(2) var<storage,read_write> y:array<f32>;
                @compute @workgroup_size(32)
                fn main(@builtin(global_invocation_id) i:vec3u) {
                    let src=i.y*32u+i.x;
                    let dst=i.y*64u+i.x;
                    y[dst]=x[src];
                    y[dst+32u]=shape[src];
                }",
                &[&x, shape_latent, concat],
                [1, n, 1],
            );
            concat
        } else {
            &x
        };
        let save = shared.as_ref().filter(|_| step.guided);
        model.predict(&time, Branch::Image { input, save }, &positive);
        let grid = [count.div_ceil(256), 1, 1];
        if let Some(saved) = save {
            model.predict(&time, Branch::Unconditional { saved }, &negative);
            gpu.run(
                include_str!("flow/moments.wgsl"),
                &[&x, &positive, &negative, &coeff, &partials],
                [256, 1, 1],
            );
            gpu.run(
                include_str!("flow/guidance.wgsl"),
                &[&partials, &x, &ratio],
                [1, 1, 1],
            );
            gpu.run(
                include_str!("flow/euler.wgsl"),
                &[&x, &positive, &negative, &coeff, &ratio],
                grid,
            );
        } else {
            gpu.run(
                "
                @group(0) @binding(0) var<storage,read_write> x:array<f32>;
                @group(0) @binding(1) var<storage,read> v:array<f32>;
                @group(0) @binding(2) var<storage,read> coeff:array<f32>;
                @compute @workgroup_size(256)
                fn main(@builtin(global_invocation_id) i:vec3u) {
                    if(i.x<arrayLength(&x)) { x[i.x]-=coeff[0]*v[i.x]; }
                }",
                &[&x, &positive, &coeff],
                grid,
            );
        }
        gpu.submit();
        work()?;
        // Avoid enqueuing the entire sampling run ahead of a slow device.
        gpu.sync().await;
    }
    if let Some(stats) = stats {
        let out = gpu.alloc(count);
        affine(gpu, &x, &out, stats, false, &mut scratch);
        gpu.sync().await;
        gpu.free(&x);
        Ok(out)
    } else {
        Ok(x)
    }
}
