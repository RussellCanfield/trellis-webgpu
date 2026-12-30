# TRELLIS.2 browser benchmark

Rust/WASM took **152.71 seconds** from Generate to a saved PBR GLB. The upstream C# AOT build took **339.48 seconds** on the same machine. That is a **2.22× end-to-end speedup** for this image, including repair, smoothing, simplification, UV layout, baking and file export.

[Download the measured Rust GLB](../public/scout.glb) · [Input PNG](../public/scout.png) · [Rust report](rust.json) · [Upstream report](upstream.json)

![Scout reconstructed by the Rust browser build](studio.png)

## Measured on December 29, 2026

Both runs used the same transparent Scout cutout, local TRELLIS.2-4B checkpoints, 512 px inference, seed 42, 12 steps per sampler, smoothing, a 300,000 triangle target and two 2048 × 2048 PNG maps. Both used WebGPU in headless Chrome 159.0.8154.113 on an Apple M4 Max with 64 GiB unified memory. Each run started with a fresh browser profile. There was one timed production run per implementation, so these numbers do not establish typical performance on other inputs or devices.

| Stage or output | Upstream C# AOT | Rust/WASM |
| --- | ---: | ---: |
| Structure sampling | 128.2 s | 54.33 s |
| Shape sampling | 113.2 s | 44.15 s |
| Texture sampling | 65.8 s | 28.61 s |
| **All three samplers** | **307.2 s** | **127.09 s** |
| **Generate through saved GLB** | **339.48 s** | **152.71 s** |
| Occupied cells | 3,609 | 3,612 |
| Exported triangles | 298,488 | 300,000 |
| Exported vertices including seams | 192,779 | 182,011 |
| GLB size | 21.95 MB | 15.61 MB |

The 2.42× sampling speedup accounts for most of the time saved. The Rust shaders cache cross-attention keys and values and use tiled projections and streaming attention. Both builds run GPU inference, with differences in shaders, precision, storage and scheduling. The benchmark measures the combined implementation. It cannot isolate the effect of the programming language.

**Finishing is slower in Rust.** In the Rust worker, remeshing took 4.23 s, smoothing and simplification 1.58 s, UV layout 0.13 s and baking through transfer preparation 8.45 s. The worker finished at 152.16 s. These stages run on the CPU in WASM. Upstream runs them on the GPU and reported 3.8 s combined before PNG and GLB encoding. The largest opportunity in the Rust finishing path is projecting texels onto nearby source triangles during baking.

## Export checks

Both GLBs passed the Khronos glTF validator with zero errors and warnings. Both contain normalized UV coordinates, smooth normals, an sRGB base color PNG and a linear PNG with roughness in green and metallic in blue. The [inspection script](../scripts/inspect-glb.mjs) welds exact duplicate positions before counting edges so UV cuts do not appear as holes.

| Check | Upstream C# AOT | Rust/WASM |
| --- | ---: | ---: |
| Vertices after welding | 148,357 | 149,658 |
| Unique edges | 447,310 | 450,000 |
| Edges with one incident face | 0 | 0 |
| Edges with more than two faces | 422 | 0 |
| Two-face edges with inconsistent winding | 2,342 | 0 |
| Zero-area UV triangles | 0 | 0 |
| Summed UV triangle area / atlas area | 32.61% | 38.08% |

The Rust repair builds a one-voxel shell, fills enclosed voids, extracts the exterior with marching cubes and checks local connectivity before collapsing edges. Upstream uses its own device remesher and atlas. The occupancy counts also differ slightly. The two outputs have comparable export features, with no claim of identical geometry or appearance. Edge checks alone cannot establish that a model is printable or free of self-intersections.

## Timing boundaries

The clocks include each app’s local weight loading and caching, generation, export and saving the file. They exclude page setup, internet downloads, the optional opaque-photo segmentation and post-run checks. The [upstream demo](https://lostbeard.github.io/SpawnDev.ILGPU.ML/image-to-3d) identified its AOT build as 2026-12-28 08:51:04 UTC. The harness polls its result every 500 ms and uses the displayed sampler times, rounded to 0.1 s. Rust signals completion from the worker and its sampler intervals run from the first step notification through the next decoder load request, including synchronization and weight disposal.

## Reproduce

Install the [studio prerequisites](../README.md#run-locally), then run the following in `studio/`. An installed desktop Chrome with WebGPU is required. Allow about 11 GB for the local mirror plus space for a temporary upstream browser cache. Run one benchmark at a time with other GPU workloads idle.

```sh
npm run models
npm run bench:upstream -- --probe
npm run bench:upstream
npm run bench:rust
node scripts/inspect-glb.mjs test-results/upstream/scout.glb test-results/rust/scout.glb
```

The upstream harness loads the published AOT app and small configuration files. It serves the same verified local weight files with HTTP byte ranges, applies isolation headers, and blocks external browser traffic before loading Scout. It checks the defaults before starting. The published build may change. Compare the build marker in the report before treating a later run as a repeat of this measurement.

The Rust harness builds the production app with the same local mirror, blocks external requests, and exercises the page's Generate and Export controls. `STEPS=6 npm run bench:rust` measures a lower step count separately. Results go to `test-results/upstream/` and `test-results/rust/`. Copy them before running Playwright again, which clears its results directory. For regression work, repeat each test several times on the same device and compare medians alongside the generated models.
