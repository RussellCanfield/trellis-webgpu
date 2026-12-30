# Trellis Studio

Turn one photo into a three-dimensional, vertex-colored GLB in desktop Chrome. The page runs the **512 px Microsoft TRELLIS.2-4B** pipeline on the local GPU. Drop or paste an image, adjust sampling, inspect the mesh, and export it. With a transparent PNG the entire reconstruction runs through Rust/WASM and WebGPU. Opaque photos can first use a small U²-Netp model via ONNX Runtime Web.

[Performance on Apple M4 Max](benchmarks/README.md) · [Example GLB](public/scout.glb) · [Example input](public/scout.png)

![The generated Scout mesh in Trellis Studio](benchmarks/studio.png)

## Run locally

Use Node.js 22 or newer, Rust stable with Cargo, a POSIX shell, and Chrome with WebGPU enabled. Start in the repository root.

```sh
cd studio
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.114 --locked
npm ci
npm run dev
```

Open the local URL printed by Vite. The example mesh loads immediately. **Generate model** starts inference. The first colored run retrieves roughly 11 GB of model weights from Hugging Face and caches them in origin-private browser storage. The source image stays in the browser. For a local mirror, run these commands in `studio/` before starting Vite.

```sh
npm run models
VITE_MODEL_BASE=./models/ npm run dev
```

The downloader verifies SHA-256 against [the pinned manifest](src/models.json) and reuses existing files. To keep using the local mirror, put `VITE_MODEL_BASE=./models/` in `.env.local`. The local checkpoints are ignored by Git.

## Using the studio

- Pick one visible object on a plain background. A transparent PNG avoids segmentation. If the automatic mask misses details, supply a cutout.
- Begin at 12 steps and seed 42. Lower steps trade reconstruction quality for time. Changing the seed changes the generated object. Turning off color skips the last flow transformer and decoder.
- The triangle setting is approximate. **Full mesh** retains the raw dual grid, which can exceed two million triangles. The smaller settings cluster connected vertices and smooth the result.
- Drag to orbit, scroll to zoom, and right-drag to pan. The three shading modes leave the exported geometry and colors intact. The previous model remains available during a run and after cancellation.
- One view cannot determine the unseen side. Inspect all sides, thin surfaces, seams and detached parts. This is a visual mesh. Open edges or inconsistent winding can require repair for printing. Materials use vertex colors, without UV atlases or baked PBR maps.

## Architecture

The independent application has no .NET or Blazor build or runtime dependency. The C# implementation remains in the parent repository for reference. The port uses the following parts of [SpawnDev.ILGPU.ML](../SpawnDev.ILGPU.ML/Trellis2) as its reference.

| Stage | Rust implementation | Work |
| --- | --- | --- |
| Image and conditioning | [image.rs](trellis/src/image.rs), [dino.rs](trellis/src/flow/dino.rs) | Alpha crop, Lanczos resize, normalization, DINOv3 ViT-L/16 |
| Three samplers | [flow.rs](trellis/src/flow.rs), [schedule.rs](trellis/src/flow/schedule.rs) | Structure, shape and material flows, guidance and Euler updates |
| GPU math | [math.rs](trellis/src/math.rs), [shaders](trellis/src/math) | Tiled matrix multiplication, streaming attention, subgroup and portable paths |
| Decoders | [sparse.rs](trellis/src/sparse.rs), [sparse kernels](trellis/src/sparse) | Dense occupancy, sparse 3D convolutions, guided subdivision, dual-grid mesh |
| Finishing | [finish.rs](trellis/src/finish.rs) | Connected vertex clustering, mesh cleanup and bilateral smoothing |

The worker runs the Rust graph. [The WebGPU host](src/gpu.ts) submits command buffers, reuses scratch allocations and releases checkpoints between stages. [The loader](src/weights.ts) streams SafeTensors into GPU buffers one tensor at a time. Large weights keep the checkpoint precision. Small constants and activations use float32. Three.js renders the result with WebGL 2 and writes the GLB.

The GPU must expose at least 512 MiB per storage binding. Several GiB of available GPU memory are needed even though only one checkpoint is active. Very dense inputs can exceed device limits. Tests ran on an M4 Max with 64 GiB unified memory. Other GPUs may be slower or run out of memory. Higher-resolution cascade pipelines, rigging and animation remain in the upstream application.

## Verification and hosting

```sh
npm test
npm run models
TRELLIS_E2E=1 npm test
npm run build
npm run preview
```

The standard tests check Rust behavior, GPU kernels against scalar references, and the browser viewer. Extended tests also check background removal and full inference on the example. The full run takes several minutes. See [benchmark instructions](benchmarks/README.md) for the separate production and upstream measurements.

Host `dist/` on HTTPS or localhost. Set the `Cross-Origin-Opener-Policy` header to `same-origin` and `Cross-Origin-Embedder-Policy` to `require-corp` for multithreaded background removal. For a standalone deployment using Hugging Face, build with `VITE_MODEL_BASE='' npm run build`. Local mirror builds expect the checkpoint files under the configured base. The preview server serves the local mirror at `./models/` without copying the weights into `dist/`.

## Credits

The Rust and WGSL port derives from Todd Tanner's [SpawnDev.ILGPU.ML](https://github.com/LostBeard/SpawnDev.ILGPU.ML) under the [MIT license](../LICENSE.txt). Model weights are separate downloads, subject to the terms on each model card.

- [Microsoft TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) and [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large)
- [DINOv3 ViT-L/16 via timm](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m)
- [U²-Netp ONNX](https://huggingface.co/BritishWerewolf/U-2-Netp)

The [Scout input](public/scout.png) was made with built-in image generation using [this prompt](benchmarks/scout-prompt.txt). The bundled 3D example is a real reconstruction from the Rust browser pipeline.
