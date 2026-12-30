//! The 512 px TRELLIS.2 image-to-3D pipeline. The only JS calls in the
//! inference graph are the WebGPU host operations defined in gpu.rs.
mod gpu;
pub use gpu::{Gpu, Tensor, Weights};
mod finish;
pub mod flow;
mod image;
pub mod math;
pub mod sparse;

use anyhow::{ensure, Result};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Model {
    positions: Vec<f32>,
    indices: Vec<u32>,
    colors: Vec<f32>,
}
#[wasm_bindgen]
impl Model {
    pub fn positions(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.positions)
    }
    pub fn indices(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.indices)
    }
    pub fn colors(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.colors)
    }
}

// Keep the JS/WASM boundary flat so JS callers need no Rust config object.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub async fn generate(
    host: gpu::Host,
    rgba: Vec<u8>,
    width: usize,
    height: usize,
    seed: u32,
    steps: usize,
    texture: bool,
    target: usize,
) -> Result<Model, JsValue> {
    console_error_panic_hook::set_once();
    let gpu = Gpu(host);
    run(
        &gpu,
        &rgba,
        width,
        height,
        Options {
            seed,
            steps,
            texture,
            target,
        },
    )
    .await
    .map_err(|e| JsValue::from_str(&format!("{e:#}")))
}

struct Options {
    seed: u32,
    steps: usize,
    texture: bool,
    target: usize,
}

async fn run(
    gpu: &Gpu,
    rgba: &[u8],
    width: usize,
    height: usize,
    options: Options,
) -> Result<Model> {
    let Options {
        seed,
        steps,
        texture,
        target,
    } = options;
    ensure!((1..=30).contains(&steps), "Expected 1 to 30 steps");
    let image = image::prepare(rgba, width, height)?;
    let w = gpu.load("dino").await?;
    gpu.status("Encoding image");
    let cond = flow::dino(gpu, &w, &image).await?;
    gpu.release(w).await;

    let grid: Vec<u32> = (0..4096)
        .flat_map(|i| [i / 256, (i / 16) % 16, i % 16])
        .collect();
    let w = gpu.load("ss").await?;
    let structure = flow::sample(gpu, &w, &cond, &grid, None, "ss", seed, steps).await?;
    gpu.release(w).await;

    let w = gpu.load("ssdec").await?;
    let coords = sparse::structure(gpu, &w, &structure).await?;
    gpu.free(&structure);
    gpu.release(w).await;
    let tokens = coords.len() / 3;
    ensure!(
        tokens > 0,
        "Empty structure. Try a clearer cutout or more sampling steps."
    );
    gpu.status(&format!("Found {tokens} shape tokens"));

    let w = gpu.load("shape").await?;
    let shape = flow::sample(gpu, &w, &cond, &coords, None, "shape", seed, steps).await?;
    gpu.release(w).await;
    let w = gpu.load("shapedec").await?;
    let mut geo = sparse::shape(gpu, &w, &shape, &coords).await?;
    gpu.release(w).await;
    ensure!(
        !geo.indices.is_empty(),
        "No surface. Try a simpler subject or more sampling steps."
    );

    let mut colors = Vec::new();
    if texture {
        let w = gpu.load("tex").await?;
        let tex = flow::sample(gpu, &w, &cond, &coords, Some(&shape), "tex", seed, steps).await?;
        gpu.release(w).await;
        let w = gpu.load("texdec").await?;
        colors = sparse::texture(gpu, &w, &tex, &coords, &geo).await?;
        gpu.free(&tex);
        gpu.release(w).await;
        // The reference writes base color to an sRGB texture. glTF COLOR_0
        // is linear, so convert before storing the samples on mesh vertices.
        for c in &mut colors {
            *c = if *c <= 0.04045 {
                *c / 12.92
            } else {
                ((*c + 0.055) / 1.055).powf(2.4)
            };
        }
    }
    gpu.free(&shape);
    gpu.free(&cond);
    ensure!(
        geo.positions.iter().chain(&colors).all(|x| x.is_finite()),
        "Invalid output from WebGPU"
    );
    if target > 0 {
        gpu.status("Simplifying mesh");
        finish::simplify(&mut geo.positions, &mut geo.indices, &mut colors, target);
        ensure!(
            !geo.indices.is_empty(),
            "Try full mesh resolution for this subject."
        );
    }
    gpu.status("Orienting faces");
    sparse::orient(&mut geo);
    // Reference generator frame is Z-up. Rotate to glTF's Y-up frame.
    for v in geo.positions.chunks_exact_mut(3) {
        let y = v[1];
        v[1] = v[2];
        v[2] = -y;
    }
    Ok(Model {
        positions: geo.positions,
        indices: geo.indices,
        colors,
    })
}
