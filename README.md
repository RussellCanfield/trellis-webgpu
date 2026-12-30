# Trellis Studio

Build game assets on your computer. Turn a cutout into a 3D model, fit a humanoid rig, preview motion and generate a voice line or sound effect. Export a **GLB** for the mesh and animations, **BVH** for a reusable motion take and **WAV** for audio.

[Run Studio](#run-studio) · [Choose a model](#choose-a-model) · [Try the examples](#try-the-examples) · [Known limitations](#known-limitations) · [Benchmarks](studio/benchmarks/local.md)

![Scout in the 3D model workspace with a transparent input, quality selector and textured preview](studio/benchmarks/game-studio.jpg)

[Scout input](studio/public/scout.png) · [Textured GLB](studio/public/scout.glb) · [Animated GLB](studio/benchmarks/scout-run.glb) · [Shield impact](studio/public/shield.wav) · [Voice sample](studio/public/scout-voice.wav)

## Run Studio

Use desktop Chrome with WebGL 2, Git, Node.js 22+, stable Rust with rustup and a POSIX shell. For optional Python workers, install [uv](https://docs.astral.sh/uv/) and curl. The commands below start **Local Studio**, which serves the editor and runs local jobs on the same computer.

```sh
git clone --depth 1 https://github.com/RussellCanfield/trellis-webgpu.git
cd trellis-webgpu/studio
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.114 --locked
npm ci
npm run local
```

Open [127.0.0.1:5180](http://127.0.0.1:5180). Leave the terminal running. On subsequent launches, run `npm run local` from `studio/`. If the port is busy, use `STUDIO_PORT=5181 npm run local` and open the printed URL.

Use the theme icon next to Help to choose **System**, **Light** or **Dark**. Studio remembers your choice in this browser.

**Try it before downloading any models.** Open **Character** with Scout loaded. Wait for the 17 joints to appear, choose **Walk** in Motion preview, then **Export rig**. You can also import an unrigged GLB, load a BVH, make synth effects and listen to the supplied recordings.

<details>
<summary>Browser-only development and static hosting</summary>

After the same setup through `npm ci`, use `npm run dev` and open the Vite URL. This edition includes TRELLIS.2 through WebGPU, rigging, clip import and the browser synth. Local Python and MLX workers require `npm run local`.

For a standalone site, run `VITE_MODEL_BASE='' npm run build` and serve `studio/dist/` over HTTPS. Visitors need a WebGPU device with a 512 MiB storage buffer binding limit for TRELLIS.2. First use can fetch about 11 GB of checkpoints. Browser storage eviction can trigger another download. See [hosting and headers](studio/README.md#verification-and-hosting).

</details>

## Choose a model

Open **Setup** to see hardware support, approximate download sizes and installed tools. Choose **Install** for a missing model, then **Use** or select it in the workspace. **3D model → Quality** and **Character → Add motion** are independent. Changing animation providers keeps your mesh.

| Pick this when you want… | Select | Strength | Trade-off |
| --- | --- | --- | --- |
| A quick shape check | **Quick preview** · TripoSR | CPU, 1.68 GB, vertex colors | Less surface detail, no UV or PBR maps |
| A textured asset | **High detail** · TRELLIS.2 | WebGPU, 11.01 GB, repair and two 2K material maps | High GPU memory demand and longer generation |
| A native GPU comparison | **Native PBR · Test** · TRELLIS.2 | Reuses dense weights without browser inference | [Extra build](studio/README.md#local-studio-with-configurable-models), fixed settings, slower in our Mac trial |
| Prompted character motion on a Mac | **Text · Kimodo** | Apple Silicon, 2.41 GB, adjustable duration | Loop selection can omit part of the action |
| Prompted motion on CPU or CUDA | **Text · UniMate** | 2.18 GB, conditioned on fitted joints | Short takes, [noncommercial checkpoint](https://huggingface.co/Linzhan/UniMate/blob/main/LICENSE) |
| A transition toward a photo pose | **Reference photo · MotionBricks** | CPU, one image, no pose library | [Manual setup](studio/README.md#animate-from-a-reference-photo), estimated depth, no continuous performance |
| A quick interface or arcade cue | **Sound FX → Synthesizer** | Instant, eight adjustable presets, no weights | Mono, limited to the preset sounds |
| Foley or ambience from text | **Sound FX → AI effects** · Stable Audio 3 Small SFX | Apple Silicon, 1.31 GB, stereo | 1–30 seconds in Studio, may need several seeds |
| Dialogue | **Voice** · Ming 3.0 | Apple Silicon, 3 GB, five preset speakers and voice descriptions | Short lines, pronunciation varies, no lip sync |

Sizes cover model assets, excluding runtime dependencies. For a smaller browser download, **Q8 texture** reduces the textured pipeline to 9.80 GB and kept Scout’s geometry intact. **Q8 all flows** reaches 7.38 GB but changed the back of Scout’s helmet. [Compare the results](studio/benchmarks/README.md#q8-comparison) and [prepare Q8 files](studio/README.md#optional-q8-weights).

<details>
<summary>See Setup and install models from the terminal</summary>

![Setup on Apple Silicon showing installed sizes and the separate controls for each task](studio/benchmarks/game-setup.jpg)

Run only the commands you need from `studio/`. Reload the editor after a command-line installation.

```sh
npm run models:triposr   # Quick preview
npm run models           # TRELLIS.2 dense checkpoints
npm run models:kimodo    # Text motion on Apple Silicon
npm run models:motion    # UniMate
npm run models:sfx       # Stable Audio 3 Small SFX
npm run models:ming      # Ming 3.0 speech
```

Weights live under `studio/models/`. **Remove** verifies and removes known weight files. Shared files, Python environments, Q8 packs, browser caches and exported assets can still occupy disk space.

</details>

## Try the examples

**Follow a generation job.** The same panel shows the model, current stage and elapsed time for 3D, motion, AI effects and voice. A percentage appears when the worker reports progress for a stage. Use **Cancel generation** to stop the job.

![TripoSR generating a model with elapsed time and a cancel button](studio/benchmarks/game-progress.png)

### Reconstruct Scout

Drop the [Scout PNG](studio/public/scout.png) into **3D model**. Use **Quick preview** to check the silhouette. For a textured GLB, select **High detail**, expand **Generation settings**, and use original weights, 12 steps, seed 42, a 300,000 triangle target and PBR textures. Choose **Generate model**, orbit to check the back, then **Export GLB**.

On one M4 Max with 64 GiB, the repeat CPU preview took 6 seconds. The browser PBR run took 148 seconds through export and the experimental native run took 301 seconds. These paths do different work. See [test conditions and outputs](studio/benchmarks/local.md#image-to-3d).

### Rig and animate a character

![Dark theme showing Scout with its fitted skeleton, motion preview and Kimodo controls](studio/benchmarks/game-character.jpg)

1. Open **Character** with an upright humanoid. Check **Facing direction**. In **Rest pose**, adjust the wrists, elbows and knees, then orbit to inspect joint depth.
2. Under **Add motion**, select **Text · Kimodo** and try `A standing person waves hello with their left hand.` Start with four seconds, seed 42 and Loop off. Alternatively, try **Text · UniMate** or import a BVH.
3. Choose **Generate motion**, inspect the take and **Save BVH** before trying another. **Export rig** includes the five built-in animations and one extra take.

**Try a finished character.** Download [Scout running](studio/benchmarks/scout-run.glb) and open it in a glTF viewer or game engine. Select **Loop · Run**. To reproduce this example, generate Scout with **Quick preview**, open **Character**, select **Text · Kimodo** and use `Run`, four seconds, seed 43 and **Loop** on. This example uses vertex colors.

### Make sounds and dialogue

| [Sound FX](studio/benchmarks/game-sfx.jpg) | [Voice](studio/benchmarks/game-voice.jpg) |
| --- | --- |
| ![Shield impact with two trim handles and precise start and end times](studio/benchmarks/game-sfx.jpg) | ![Ming speaker, script and waveform](studio/benchmarks/game-voice.jpg) |
| Open **AI effects** to preview the [shield impact](studio/public/shield.wav). Trim from 0.100 to 2.350 seconds to match the [2.25-second cut](studio/benchmarks/sfx/shield-trim.wav). | Choose Emma, English and *Scout online. Ready for the next mission.* [Hear the result](studio/public/scout-voice.wav) |

In **Sound FX**, select a take and choose **Trim**. Drag the two handles or enter start and end times in seconds. Use the browser player to preview the selection. **Save as new take** keeps the original in the session. **Save WAV** downloads the current selection directly. Import the audio separately into your game engine. [More audio examples and setup](studio/README.md#sound-effects-and-voice)

For a different effect, try *A single sci-fi laser blaster shot with a descending electronic zap and a short echo.* Use 2 seconds and seed 11. [Hear the laser](studio/benchmarks/sfx/laser.wav) or [see the prompts and settings](studio/benchmarks/sfx/requests.json).

## Known limitations

- **Hidden surfaces are estimates.** Thin parts can merge, gaps can close and repair can fill cavities. Inspect the model from all sides. Check mesh density and collision geometry before shipping.
- **Rigging assumes an upright humanoid.** Use separated limbs and an embedded, static GLB. The fitter lacks finger and face controls. Check shoulders, feet and intersections in motion.
- **Looping is experimental.** Matching endpoints can still produce a hitch. One four-second Kimodo backflip yielded a 0.40-second loop at seed 42 and 3.37 seconds at seed 43. Preview multiple repeats and keep the full take. [Loop trials](studio/benchmarks/local.md#kimodo-and-unimate)
- **Save before reloading.** The editor keeps one extra animation and up to 12 takes per audio workspace in memory. Recovering a pending local job retrieves its output file, not the scene.
- **Local jobs run one at a time.** The Rust service listens on loopback. Keep it off the public network. Browser WebGPU jobs and other GPU applications can still compete for memory.

## Guides and credits

[Studio setup and troubleshooting](studio/README.md) · [Architecture and API](studio/ARCHITECTURE.md) · [Browser benchmarks](studio/benchmarks/README.md) · [Local model trials](studio/benchmarks/local.md)

Code is distributed under the [MIT license](LICENSE.txt). See [credits and model terms](studio/README.md#credits) before using or distributing model assets.
