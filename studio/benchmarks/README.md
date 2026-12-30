# TRELLIS.2 browser benchmark

[Local CPU, Metal and motion trials](local.md)

Rust/WASM took **148.00 seconds** from Generate to a saved PBR GLB. The [SpawnDev.ILGPU.ML](https://github.com/LostBeard/SpawnDev.ILGPU.ML) C# AOT reference build took **339.48 seconds** on the same machine. That is a **2.29× end-to-end speedup** for this image, including repair, smoothing, simplification, UV layout, baking and file export.

[Download the measured Rust GLB](../public/scout.glb) · [Input PNG](../public/scout.png) · [Rust report](rust.json) · [C# report](upstream.json)

![Scout reconstructed by the Rust browser build](studio.png)

## Measured on December 29, 2026

Both runs used the same transparent Scout cutout, local TRELLIS.2-4B checkpoints, 512 px inference, seed 42, 12 steps per sampler, smoothing, a 300,000 triangle target and two 2048 × 2048 PNG maps. Both used WebGPU in headless Chrome 159.0.8154.113 on an Apple M4 Max with 64 GiB unified memory. Each run started with a fresh browser profile. There was one timed production run per configuration, so these numbers do not establish typical performance on other inputs or devices.

| Stage or output | C# AOT reference | Rust/WASM |
| --- | ---: | ---: |
| Structure sampling | 128.2 s | 58.82 s |
| Shape sampling | 113.2 s | 47.50 s |
| Texture sampling | 65.8 s | 30.15 s |
| **All three samplers** | **307.2 s** | **136.46 s** |
| **Generate through saved GLB** | **339.48 s** | **148.00 s** |
| Occupied cells | 3,609 | 3,612 |
| Exported triangles | 298,488 | 300,000 |
| Exported vertices including seams | 192,779 | 182,011 |
| GLB size | 21.95 MB | 15.61 MB |

The sampling intervals were 2.25× faster overall. Rust overlaps CPU mesh repair with texture sampling, so the texture interval includes any time waiting for repair. The Rust shaders cache cross-attention keys and values and use tiled projections and streaming attention. Both builds run GPU inference, with differences in shaders, precision, storage and scheduling. The benchmark measures the combined implementation. It cannot isolate the effect of the programming language.

## Q8 comparison

Use [Q8 texture](../README.md#optional-q8-weights) to preserve the original structure and shape stages. In the [Scout run](rust-q8-texture.json) the positions, normals, triangle indices and UVs matched the reference exactly. The 300,000-triangle GLB passed Khronos glTF Validator with zero errors and warnings. It took 140.98 s in a separate session. The GPU load varied between sessions, so these timings cannot establish a speedup.

![Scout from the side, front and back, original weights above and texture-only Q8 below](q8-texture-comparison.png)

| Compared with original Scout | [Texture only](q8-texture-comparison.json) | [All three flows](q8-comparison.json) |
| --- | ---: | ---: |
| Checkpoint download | 9.80 GB | 7.38 GB |
| Peak WebGPU storage buffers | 3.29 GB | 3.05 GB |
| Occupied cells (original 3,612) | 3,612 | 3,563 |
| Silhouette intersection over union | 100% | 97.63% |
| Dark pixels in rear helmet patch | 0 / 10,240 | 10,240 / 10,240 |
| Base color mean absolute difference | 1.33 | 21.87 |
| Roughness mean absolute difference | 0.67 | 22.24 |
| Metallic mean absolute difference | 0.94 | 42.85 |

The [comparison script](../scripts/compare.mjs) renders six unlit orthographic views at 512 × 512 from the same cameras. It compares encoded color and linear material samples on a 0–255 scale at overlapping pixels. Changes in geometry affect those comparisons. For the 12-step, seed 42 Scout fixture the texture-only check requires identical mesh attributes and indices, less than 5 mean absolute difference per map and at most 1% additional dark pixels in a 128 × 80 patch on the back of the helmet. A pixel counts as dark if all three color channels are below 50. These checks apply only to the benchmark.

### Experimental all-flow Q8

Quantizing all three transformers reduced the textured download by 33.0% and peak inference storage buffers by 7.3%. Scout gained a black panel on the back of the helmet and cyan eyes. Changing occupancy can assign different initial noise to a voxel because sampling uses the position in the ordered list of occupied cells. Preserving both geometry stages fixes the observed artifact. This comparison does not isolate the contribution of each geometry stage.

![Scout from the side, front and back, original weights above and Q8 below](q8-comparison.png)

These two runs used the same Scout settings and hardware as above. **Unreal workloads were competing for the GPU.** Q8 ran first, followed by a fresh original-weight run. The four-second gap is inconclusive with one run each and variable GPU load. The older 148.00 s observation used the original weights. The fresh baseline reproduced its mesh and map hash.

| Measurement | [Original rerun](rust-q8-baseline.json) | [Q8](rust-q8.json) |
| --- | ---: | ---: |
| Checkpoint bytes served | 11,010,763,998 | 7,379,856,766 |
| Peak WebGPU storage buffers | 3,286,245,672 B | 3,046,579,848 B |
| Structure / shape / texture sampling | 64.64 / 52.12 / 33.17 s | 62.76 / 50.86 / 32.70 s |
| Generate through saved GLB | 163.54 s | 159.54 s |
| Occupied cells | 3,612 | 3,563 |
| Triangles | 300,000 | 300,000 |
| Vertices including UV seams | 182,011 | 181,682 |
| GLB size | 15.61 MB | 15.10 MB |

The memory counter tracks allocated storage buffers, including pooled buffers until destruction. It excludes readback, driver overhead, the Three.js viewer, CPU and WASM memory. Only one checkpoint is resident at a time. Each flow file shrinks by about 1.21 GB, while the peak also depends on unquantized stages and the number of active voxels.

Both exports have two 2048 px PNGs, zero boundary or non-manifold edges after welding, consistent edge winding and no zero-area UV triangles. The Q8 GLB passed Khronos glTF Validator 2.0.0-dev.3.10 with zero errors and warnings.

## What changed in Rust

| Rust run | Texture bake | Time outside sampling intervals | Generate through saved GLB |
| --- | ---: | ---: | ---: |
| [CPU bake and sequential repair](rust-before-optimization.json) | 8.45 s | 25.61 s | 152.71 s |
| [WebGPU projection and sequential repair](rust-projection.json) | 0.67 s | 14.96 s | 134.22 s |
| [WebGPU projection and overlapping repair](rust-before-transformer.json) | 0.65 s | 10.65 s | 141.24 s |
| [Shared guidance and fused residuals](rust.json) | 0.65 s | 11.54 s | 148.00 s |

The [projection shader](../trellis/src/finish/project.wgsl) tests nearby source triangles in parallel, skipping candidates whose bounding boxes are too far away. Rust rechecks the winning triangle and resolves near ties in the original traversal order. The bake interval includes UV rasterization, projection, material sampling, edge padding and preparation of worker outputs. It excludes UV unwrapping and PNG encoding.

Repair depends only on the shape decoder. The worker now processes it in batches while the GPU samples texture. With fewer steps or textures disabled, it finishes any outstanding repair before export.

The [flow transformer](../trellis/src/flow.rs) now reuses the first self-attention result for both predictions on guided steps. This is possible because the two predictions share the input, timestep and weights until the first cross-attention layer. The sampler saves one hidden state on the device for this purpose, adding 24 MiB for 4,096 tokens. Each [projected residual](../trellis/src/math/linear.wgsl) updates the hidden state directly. Each transformer block submits its work together.

Time outside sampling covers loading, decoders, remaining mesh work and file export. GPU speed fluctuated across runs. Comparing single wall times cannot isolate the effect of individual changes.

All four Rust exports matched on the mesh buffers and both PNGs. The inspection script hashes base color, metallic-roughness, positions, normals, UVs and indices in that order. This keeps the comparison stable when the PNG encoders finish in a different order.

### Guided structure step

I compared the previous [Rust build](https://github.com/RussellCanfield/trellis-webgpu/commit/2c1fbedb8343febff466b84b31df8186cbb7455b) with the revised transformer in one Chrome session on the same WebGPU device. Both ran the structure sampler with Scout conditioning, 4,096 tokens, seed 42 and a one-step schedule. The measurement started at the first step notification and ended after GPU synchronization. Checkpoints stayed resident. Both builds returned identical structure latents.

| Measurement | Previous | Revised |
| --- | ---: | ---: |
| Dispatches per guided step | 939 | 782 |
| Queue submissions per guided step | 151 | 61 |
| Warmup, excluded | 6,142.90 ms | 5,265.42 ms |
| Pair 1, previous first | 5,221.63 ms | 5,020.47 ms |
| Pair 2, revised first | 5,682.86 ms | 5,204.49 ms |
| Pair 3, revised first | 5,551.68 ms | 5,233.59 ms |
| Pair 4, previous first | 4,995.88 ms | 5,320.61 ms |
| **Median** | **5,386.66 ms** | **5,219.04 ms** |

The median guided step took 3.1% less time in this small test. The full 12-step export took 148.00 s, up from 141.24 s in the prior run. These measurements show fewer GPU commands and do not establish an end-to-end speedup over the previous Rust build.

## Export checks

Both GLBs passed the Khronos glTF validator with zero errors and warnings. Both contain normalized UV coordinates, smooth normals, an sRGB base color PNG and a linear PNG with roughness in green and metallic in blue. The [inspection script](../scripts/inspect-glb.mjs) welds exact duplicate positions before counting edges so UV cuts do not appear as holes.

| Check | C# AOT reference | Rust/WASM |
| --- | ---: | ---: |
| Vertices after welding | 148,357 | 149,658 |
| Unique edges | 447,310 | 450,000 |
| Edges with one incident face | 0 | 0 |
| Edges with more than two faces | 422 | 0 |
| Two-face edges with inconsistent winding | 2,342 | 0 |
| Zero-area UV triangles | 0 | 0 |
| Summed UV triangle area / atlas area | 32.61% | 38.08% |

The Rust repair builds a one-voxel shell, fills enclosed voids, extracts the exterior with marching cubes and checks local connectivity before collapsing edges. The C# reference uses its own device remesher and atlas. The occupancy counts also differ slightly. The two outputs have comparable export features, with no claim of identical geometry or appearance. Edge checks alone cannot establish that a model is printable or free of self-intersections.

## Timing boundaries

The clocks include each app’s local weight loading and caching, generation, export and saving the file. They exclude page setup, internet downloads, the optional opaque-photo segmentation and post-run checks. The [C# demo](https://lostbeard.github.io/SpawnDev.ILGPU.ML/image-to-3d) identified its AOT build as 2026-12-28 08:51:04 UTC. The harness polls its result every 500 ms and uses the displayed sampler times, rounded to 0.1 s. Rust signals completion from the worker and its sampler intervals run from the first step notification through the next decoder load request, including synchronization and weight disposal.

## Reproduce

Install the [studio prerequisites](../README.md#run-locally), then run the following in `studio/`. An installed desktop Chrome with WebGPU is required. Allow about 16 GB for the local mirror with Q8 plus space for a temporary reference browser cache. Run one benchmark at a time with other GPU workloads idle.

```sh
npm run models
npm run bench:upstream -- --probe
npm run bench:upstream
npm run bench:rust
npm run models:q8
npm run bench:q8
npm run bench:compare
node scripts/inspect-glb.mjs test-results/upstream/scout.glb test-results/rust/scout.glb
```

The C# harness loads the published AOT app and small configuration files. It serves the same verified local weight files with HTTP byte ranges, applies isolation headers, and blocks external browser traffic before loading Scout. It checks the defaults before starting. The published build may change. Compare the build marker in the report before treating a later run as a repeat of this measurement.

The Rust harness builds the production app with the same local mirror, blocks external requests, and exercises the page's Generate and Export controls. `STEPS=6 npm run bench:rust` measures a lower step count separately. Results go to `test-results/upstream/` and `test-results/rust/`. For regression work, repeat each test several times on the same device and compare medians alongside the generated models.

The Q8 texture benchmark writes to `test-results/rust-q8-texture/`. Run `npm run bench:compare` after both Rust benchmarks with matching settings to generate `comparison.png` and `comparison.json` in that directory. Finish each run before building again because the exporter loads on demand from `dist/`.

For the experimental all-flow comparison run `npm run models:q8-all`, `npm run bench:q8-all` and `npm run bench:compare:all`. Those results go to `test-results/rust-q8/`.
