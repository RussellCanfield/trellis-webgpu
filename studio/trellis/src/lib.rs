//! The 512 px TRELLIS.2 image-to-3D pipeline. The only JS calls in the
//! inference graph are the WebGPU host operations defined in gpu.rs.
mod gpu;
pub use gpu::{Gpu, Tensor, Weights};
mod finish;
pub mod flow;
mod image;
pub mod math;
mod rig;
pub mod sparse;

use anyhow::{ensure, Result};
use wasm_bindgen::prelude::*;

#[derive(Default)]
#[wasm_bindgen]
pub struct Model {
    positions: Vec<f32>,
    indices: Vec<u32>,
    normals: Vec<f32>,
    uv: Vec<f32>,
    base_color: Vec<u8>,
    metallic_roughness: Vec<u8>,
}
#[wasm_bindgen]
impl Model {
    pub fn positions(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.positions)
    }
    pub fn indices(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.indices)
    }
    pub fn normals(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.normals)
    }
    pub fn uv(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.uv)
    }
    pub fn base_color(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.base_color)
    }
    pub fn metallic_roughness(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.metallic_roughness)
    }
}

// Keep the JS/WASM boundary flat so JS callers need no Rust config object.
#[cfg(not(feature = "native"))]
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

    ensure!(
        geo.positions.iter().all(|x| x.is_finite()),
        "Invalid output from WebGPU"
    );
    let mut repair = finish::Repair::new(
        bytemuck::cast_slice(&geo.positions),
        bytemuck::cast_slice(&geo.indices),
        target,
    );
    let status = |s: &str| gpu.status(s);
    let mut attrs = Vec::new();
    if texture {
        let w = gpu.load("tex").await?;
        let tex = flow::sample_with_work(
            gpu,
            &w,
            &cond,
            &coords,
            Some(&shape),
            "tex",
            seed,
            steps,
            || repair.advance(status),
        )
        .await?;
        gpu.release(w).await;
        let w = gpu.load("texdec").await?;
        attrs = sparse::texture(gpu, &w, &tex, &coords, &geo).await?;
        gpu.free(&tex);
        gpu.release(w).await;
    }
    gpu.free(&shape);
    gpu.free(&cond);
    let keys = if texture {
        sparse::mesh::expand(&coords, &geo.guide)
    } else {
        vec![]
    };
    drop(std::mem::take(&mut geo.guide));
    let (p, f) = repair.finish(status)?;
    let mut model = if texture {
        finish::bake(&p, &f, &geo, &keys, &attrs, gpu).await?
    } else {
        Model {
            normals: finish::normals(&p, &f).into_flattened(),
            positions: p.into_flattened(),
            indices: f.into_flattened(),
            ..Model::default()
        }
    };
    // Reference generator frame is Z-up. Rotate to glTF's Y-up frame.
    for v in model
        .positions
        .chunks_exact_mut(3)
        .chain(model.normals.chunks_exact_mut(3))
    {
        let y = v[1];
        v[1] = v[2];
        v[2] = -y;
    }
    Ok(model)
}

#[cfg(feature = "native")]
pub async fn native(rgba: &[u8], width: usize, height: usize) -> Result<Model> {
    run(
        &Gpu(gpu::Host::new().await?),
        rgba,
        width,
        height,
        Options {
            seed: 42,
            steps: 12,
            texture: true,
            target: 300000,
        },
    )
    .await
}
