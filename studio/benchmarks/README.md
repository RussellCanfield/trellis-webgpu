# TRELLIS.2 browser baseline

The Rust/WebGPU build completed the three sampling stages in **127.9 s**, compared with **307.9 s** in the upstream WebGPU build. That is a **2.41× speedup** for the samplers on this input and device. This is one observation per implementation, without a confidence interval. The outputs and final export paths differ.

![Scout reconstructed by the Rust browser build](studio.png)

## Measured on December 29, 2026

| Stage or output | [Upstream C# AOT](upstream.json) | [Rust/WASM](rust.json) |
| --- | ---: | ---: |
| Structure sampling | 128.6 s | 55.76 s |
| Shape sampling | 110.5 s | 43.83 s |
| Texture sampling | 68.8 s | 28.32 s |
| **All three samplers** | **307.9 s** | **127.91 s** |
| Generation through GLB | ~340 s | 140.37 s |
| Occupied cells | 3,609 | 3,612 |
| Exported triangles | 298,488 | 296,716 |
| Exported vertices | 192,779 | 145,362 |
| GLB size | 21.95 MB | 8.80 MB |

Both runs used headless Google Chrome 159.0.8154.113, Apple M4 Max, 64 GiB unified memory, a fresh browser profile, local checkpoints, and [the same transparent PNG](../public/scout.png). The model was Microsoft TRELLIS.2-4B, 512 px, seed 42, 12 steps per sampler, color enabled, with a 300,000 triangle target. Input preparation bypassed background removal. Network time for fetching checkpoints from the internet was excluded. Each app's own model loading and storage paths are included in the overall elapsed time.

The [upstream demo](https://lostbeard.github.io/SpawnDev.ILGPU.ML/image-to-3d) identified its AOT build as 2026-12-28 08:51:04 UTC. Its displayed generation time was 340 s and completion was observed after 341.47 s with polling. Its individual stage times come from the demo, rounded to 0.1 s. The Rust wall clock starts on Generate and ends when the GLB download is saved. The worker completed in 140.21 s. Each Rust sampling interval runs from the first step notification through the next decoder load request, including synchronization and weight disposal. Initial model setup before the first step falls outside that interval. All milestones are recorded in [rust.json](rust.json).

### Interpreting the numbers

- Both implementations run inference on WebGPU. This tests the overall port, including different shaders, storage, precision and scheduling. It cannot isolate a language-only effect of Rust, WASM or C#.
- The Rust graph caches cross-attention keys and values for each transformer, simplifies unconditional attention, and uses tiled GPU projections and streaming attention. Sparse decoding and mesh construction occupy much less time than sampling. Kernel performance and the number of model evaluations are the main optimization targets.
- The C# build includes narrow-band remeshing, UV layout, and 2048 px PBR texture baking. Rust exports a simplified mesh with vertex colors. Its smaller file and total time include that tradeoff. The sampler comparison is the more useful performance baseline.
- Floating-point differences propagate through sampling. The two occupancy counts are close, but they represent different sparse inputs to subsequent stages. There is no equivalence claim for visual quality.
- [The measured Rust GLB](../public/scout.glb) passed the glTF validator without errors or warnings. An edge count found 12,484 open edges and 8,970 shared edges with inconsistent winding out of 451,316 unique edges. The viewer and export use double-sided materials. Repair before using this as a watertight solid.

## Reproduce

Install the [studio prerequisites](../README.md#run-locally), then run the following in `studio/`. An installed desktop Chrome with WebGPU is required. Allow about 11 GB for the local mirror plus space for a temporary upstream browser cache. Run one benchmark at a time with other GPU workloads idle.

```sh
npm run models
npm run bench:upstream -- --probe
npm run bench:upstream
npm run bench:rust
```

The upstream harness loads the published AOT app and small configuration files. It serves the same verified local weight files with HTTP byte ranges, applies isolation headers, and blocks external browser traffic before loading Scout. It checks the defaults before starting. The published build may change. Compare the build marker in the report before treating a later run as a repeat of this measurement.

The Rust harness builds the production app with the same local mirror, blocks external requests, and exercises the page's Generate and Export controls. `STEPS=6 npm run bench:rust` measures a lower step count separately. Results go to `test-results/upstream/` and `test-results/rust/`. Copy them before running Playwright again, which clears its results directory. For regression work, repeat each test several times on the same device and compare medians alongside the generated models.
