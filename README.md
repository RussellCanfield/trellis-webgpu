# Trellis Studio

Turn a single image into a textured 3D model in desktop Chrome. Trellis Studio runs the **512 px Microsoft TRELLIS.2-4B** pipeline locally with Rust, WebAssembly and WebGPU. Your image stays in the browser.

[Try the sample input](studio/public/scout.png) · [Download the sample GLB](https://github.com/RussellCanfield/trellis-webgpu/raw/refs/heads/rust-webgpu/studio/public/scout.glb) · [See the benchmarks](studio/benchmarks/README.md)

![Scout reconstructed from the cutout on the left, with the PBR preview and export controls in Trellis Studio](studio/benchmarks/studio.png)

## Run the studio

Use desktop Chrome with hardware acceleration and WebGPU enabled. You’ll need Node.js 22+, a stable Rust toolchain with rustup, and a POSIX shell. The app builds independently of .NET and Blazor.

From the repository root, run

```sh
cd studio
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.114 --locked
npm ci
npm run dev
```

Open the URL printed by Vite. You can inspect and export the bundled Scout model immediately. To reconstruct a model, drop or paste a photo, select **Generate model**, then orbit the result and choose **Export GLB**. Start with a transparent cutout, 12 steps and a 300,000-triangle target.

The GPU needs several GiB of available memory and a WebGPU storage buffer binding limit of at least 512 MiB. See [local checkpoints](studio/README.md#run-locally) for an optional offline mirror.

## Hosting and downloads

Visitors need a compatible browser and GPU. They do not need to install the developer tools above. To publish a static build, run `VITE_MODEL_BASE='' npm run build` from `studio/` and serve `studio/dist/` over HTTPS. See the [hosting guide](studio/README.md#verification-and-hosting) for response headers.

| Action | Download on a fresh browser profile |
| --- | ---: |
| Open the page, including Scout | 17.24 MB in the Chrome preview |
| Generate geometry only | 7.48 GB of weights |
| Add PBR textures | 3.53 GB more |
| Generate a full textured model from scratch | **11.01 GB of weights in total** |

The page loads the example without downloading the model. The first generation fetches SafeTensors files from Hugging Face as each stage runs. At 100 Mbps, the weights alone take about 15 minutes under ideal conditions. Allow at least 12 GB of free browser storage. The app verifies each checkpoint and caches it in the site's private storage. Clearing site data or browser eviction can trigger another download. Automatic background removal for opaque photos adds a 4.6 MB model and about 15 MB of ONNX runtime files before transfer compression.

## What you get

- A repaired, smoothed triangle mesh with UVs and two embedded 2048 × 2048 PNGs for base color and metallic-roughness.
- A browser viewer with material, clay and wireframe modes. Preview shading leaves the exported GLB unchanged.
- An optional geometry-only mode. Turn off **PBR textures** to skip material inference and baking.

The model infers the hidden side from one view. Inspect thin parts and openings, which can change during repair. Check for disconnected parts and self-intersections before printing.

## Performance

The [Scout benchmark](studio/benchmarks/README.md) measures from Generate through saving the GLB, including local checkpoint loading, mesh repair, UV layout and texture baking. It uses Chrome 159 on an Apple M4 Max with 64 GiB of unified memory, seed 42 and 12 steps per sampler.

| Browser implementation | Three sampling stages | Through GLB download |
| --- | ---: | ---: |
| Upstream C# AOT | 307.20 s | 339.48 s |
| Rust/WASM + WebGPU | 136.46 s | 148.00 s |

This run finished **2.29× faster end to end** than upstream. Both outputs include 2K PBR maps and target 300,000 triangles. These are single observations on one machine. The [guided-step comparison](studio/benchmarks/README.md#guided-structure-step) also covers the previous Rust build. Downloading weights from the internet and background removal were outside the timed interval.

## Repository guide

| Path | Contents |
| --- | --- |
| [studio/](studio/README.md) | App setup, tests, deployment and model credits |
| [studio/trellis/src/](studio/trellis/src) | Rust inference graph, WGSL kernels, surface repair and texture baking |
| [studio/src/](studio/src) | Worker, WebGPU host, model loader, Three.js viewer and GLB export |
| [studio/benchmarks/](studio/benchmarks) | Measurements, export checks and reproduction commands |

This is a fork of [LostBeard/SpawnDev.ILGPU.ML](https://github.com/LostBeard/SpawnDev.ILGPU.ML). The original C# projects remain available for reference with their [upstream README](UPSTREAM.md). The code is [MIT licensed](LICENSE.txt). Model weights have [separate terms](studio/README.md#credits).
