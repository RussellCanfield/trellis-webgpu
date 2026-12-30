# TRELLIS.2 browser benchmark

Rust/WASM took **141.24 seconds** from Generate to a saved PBR GLB. The upstream C# AOT build took **339.48 seconds** on the same machine. That is a **2.40× end-to-end speedup** for this image, including repair, smoothing, simplification, UV layout, baking and file export.

[Download the measured Rust GLB](../public/scout.glb) · [Input PNG](../public/scout.png) · [Rust report](rust.json) · [Upstream report](upstream.json)

![Scout reconstructed by the Rust browser build](studio.png)

## Measured on December 29, 2026

Both runs used the same transparent Scout cutout, local TRELLIS.2-4B checkpoints, 512 px inference, seed 42, 12 steps per sampler, smoothing, a 300,000 triangle target and two 2048 × 2048 PNG maps. Both used WebGPU in headless Chrome 159.0.8154.113 on an Apple M4 Max with 64 GiB unified memory. Each run started with a fresh browser profile. There was one timed production run per configuration, so these numbers do not establish typical performance on other inputs or devices.

| Stage or output | Upstream C# AOT | Rust/WASM |
| --- | ---: | ---: |
| Structure sampling | 128.2 s | 56.36 s |
| Shape sampling | 113.2 s | 45.51 s |
| Texture sampling | 65.8 s | 28.72 s |
| **All three samplers** | **307.2 s** | **130.59 s** |
| **Generate through saved GLB** | **339.48 s** | **141.24 s** |
| Occupied cells | 3,609 | 3,612 |
| Exported triangles | 298,488 | 300,000 |
| Exported vertices including seams | 192,779 | 182,011 |
| GLB size | 21.95 MB | 15.61 MB |

The sampling intervals were 2.35× faster overall. Rust overlaps CPU mesh repair with texture sampling, so the texture interval includes any time waiting for repair. The Rust shaders cache cross-attention keys and values and use tiled projections and streaming attention. Both builds run GPU inference, with differences in shaders, precision, storage and scheduling. The benchmark measures the combined implementation. It cannot isolate the effect of the programming language.

## What changed in Rust

| Rust run | Texture bake | Time outside sampling intervals | Generate through saved GLB |
| --- | ---: | ---: | ---: |
| [CPU bake and sequential repair](rust-before-optimization.json) | 8.45 s | 25.61 s | 152.71 s |
| [WebGPU projection and sequential repair](rust-projection.json) | 0.67 s | 14.96 s | 134.22 s |
| [WebGPU projection and overlapping repair](rust.json) | 0.65 s | 10.65 s | 141.24 s |

The [projection shader](../trellis/src/finish/project.wgsl) tests nearby source triangles in parallel, skipping candidates whose bounding boxes are too far away. Rust rechecks the winning triangle and resolves near ties in the original traversal order. The bake interval includes UV rasterization, projection, material sampling, edge padding and preparation of worker outputs. It excludes UV unwrapping and PNG encoding.

Repair depends only on the shape decoder. The worker now processes it in batches while the GPU samples texture. With fewer steps or textures disabled, it finishes any outstanding repair before export. In the final run the last repair stage started 16.75 s into texture sampling.

The projection-only run was fastest end to end. Its sampling intervals took 119.26 s, compared with 130.59 s in the final run. The final run spent 4.31 s less outside those intervals, which include the overlapping repair. Time outside sampling covers loading, decoders, remaining mesh work and file export. One observation per configuration cannot attribute all wall-time differences to these changes.

All three Rust exports matched on the mesh buffers and both PNGs. The inspection script hashes base color, metallic-roughness, positions, normals, UVs and indices in that order. This keeps the comparison stable when the PNG encoders finish in a different order.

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
