# Trellis Studio setup and reference

[Quick start and model comparison](../README.md) · [Character rigging](#character-rigging) · [Audio](#sound-effects-and-voice) · [Troubleshooting](#troubleshooting) · [Hosting](#verification-and-hosting)

## Run locally

From the repository root, use Node.js 22+, stable Rust with rustup, a POSIX shell and desktop Chrome with WebGL 2. Git, curl and [uv](https://docs.astral.sh/uv/) support the optional model installers. The editor works with the bundled Scout model before installing any weights.

```sh
cd studio
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.114 --locked
npm ci
npm run local
```

Open [Local Studio](http://127.0.0.1:5180). Run the remaining commands from `studio/`. To change the port, stop the service and run `STUDIO_PORT=5181 npm run local`. This builds a local edition in `dist-local/` and starts the Rust service. For frontend edits, run `npm run build:local` in another terminal and reload the tab after saving your work. Restart the service after changing Rust server code.

### Appearance and progress

- The theme icon beside Help switches between **System**, **Light** and **Dark**. The choice persists per browser origin.
- For 3D, motion, AI effects and voice, check the generation panel for the model, stage and elapsed time. The percentage applies to the current stage. A moving bar means the worker has no measured fraction yet.
- **Cancel generation** stops the current job. Save GLB, BVH and WAV files you want to keep before refreshing.

## Local Studio with configurable models

Open **Setup** to install a model and see what your machine supports. **Use** switches to an installed provider. Studio remembers the last selections per browser origin. Downloads exclude dependencies. Removal preserves environments, source, Q8 packs, shared background removal and exports.

- **3D model → Quick preview** (TripoSR) runs on CPU and yields a vertex-colored mesh. A cutout works best. Use `npm run models:triposr` for command-line setup.
- **3D model → High detail** (TRELLIS.2) uses the installed local mirror in WebGPU. With the same weights, run `npm run build:native` and reload for the experimental native GPU option. This comparison uses seed 42, 12 steps, 300k target triangles and 2K PBR. For Q8 packs use the commands below.
- **Character → Add motion → Text · Kimodo** runs on Apple Silicon via the [MLX port](https://pypi.org/project/kimodo-mlx/0.3.0/), SOMA RP v1.2 and the Qwen encoder with an adapter. Use `npm run models:kimodo` for command-line setup. Review the individual model and adapter terms before distribution. Choose a duration and seed. Loop extracts and blends a section of the take, which can omit most of an action. Preview several repetitions and save the BVH before replacing a take.
- **Character → Add motion → Text · UniMate** runs on CPU or CUDA. See [setup and licensing](#local-motion-models).

[Architecture and API](ARCHITECTURE.md) · [Local measurements and reproduction](benchmarks/local.md)

## Sound effects and voice

- Open **Sound FX** or add `#fx` to the URL. Pick a sound, set duration, pitch and texture, then **Generate effect**. The [browser synthesizer](src/effects.ts) needs no weights or external service. It uses procedural presets, not text prompts.
- Open **Sound FX → AI effects** or add `#sfx`. Play the [included shield sample](public/shield.wav). On Apple Silicon install Stable Audio 3 Small SFX in **Setup** or run `npm run models:sfx`. The [Moonbox 8-bit MLX build](https://huggingface.co/moonbox-dev/stable-audio-3-small-sfx-MLX) uses a separate environment, about 1.31 GB of assets plus dependencies. Review the [Stability license](https://huggingface.co/moonbox-dev/stable-audio-3-small-sfx-MLX/blob/main/LICENSE.md) and [Gemma terms](https://huggingface.co/moonbox-dev/stable-audio-3-small-sfx-MLX/blob/main/LICENSE_GEMMA.md). Describe a sound in English, choose 1–30 seconds, then generate. Shuffle the seed for another take. Test with `TRELLIS_SFX_E2E=http://127.0.0.1:5180 npx playwright test tests/audio.spec.ts` while the service is running.
- Open **Voice** or add `#voice`. Play the [included Scout sample](public/scout-voice.wav) in either edition. For generation, install **Ming 3.0** through **Setup** or run `npm run models:ming`. This uses the [Ming 3.0 TTS](https://github.com/inclusionAI/Ming-3.0-tts) [0.5B BF16 MLX conversion](https://huggingface.co/mlx-community/Ming-3.0-tts-0.5B-bf16) and mlx-audio 0.6.13 in a separate Python 3.12 environment. The current worker requires Apple Silicon and about 3 GB of weights plus dependencies.
- Write a line of up to 220 characters in the selected language. Choose one of five English voices or **Describe a voice** and give a short delivery instruction. Audition the wording and pronunciation before use. The language menu does not translate the script. Studio remembers the speaker and language locally.
- Click a waveform to seek. In Sound FX, choose **Trim** to adjust both ends, then **Save as new take** to keep both versions. Select a take and choose **Save WAV** to download 44.1 kHz 16-bit PCM. AI effects are stereo. Voice and synth cues are mono. Audio is a separate game asset. The last 12 takes per audio workspace live in the tab until reload. Save any you want to keep.
- On this M4 Max the first standalone Scout line produced 2.80 seconds of speech in 4.67 seconds wall time with a 3.62 GB process peak footprint. Run `TRELLIS_MING_E2E=http://127.0.0.1:5180 npx playwright test tests/audio.spec.ts` while local Studio is running to exercise the real voice worker.

## Browser-only edition

After `npm ci`, run `npm run dev` for Vite with live reload. This edition has no local jobs API. Use it for browser TRELLIS.2, GLB and BVH import, rigging and the sound synthesizer.

Open the local URL printed by Vite. The example mesh loads immediately. **Generate model** starts browser inference. The first textured run retrieves roughly 11 GB of model weights from Hugging Face and caches them in origin-private browser storage. The source image stays in the browser. For a local mirror, run these commands in `studio/` before starting Vite.

```sh
npm run models
VITE_MODEL_BASE=./models/ npm run dev
```

The downloader verifies SHA-256 against [the pinned manifest](src/models.json) and reuses existing files. To keep using the local mirror, put `VITE_MODEL_BASE=./models/` in `.env.local`. The local checkpoints are ignored by Git.

## Optional Q8 weights

Change **Model weights** under **3D model → Generation settings**. The selection is saved locally for each build default. Switch off PBR to skip texture weights entirely. Original and Q8 texture then use the same 7.48 GB of geometry weights. Q8 all flows reduces that to 5.06 GB and can introduce artifacts. A smaller download does not guarantee a fit in GPU memory. The worker checks required Q8 files with HTTP HEAD before loading large shared checkpoints. Serve these files with HEAD support and their correct content lengths. Cached checkpoints are reused by digest, so switching profiles can accumulate files from several profiles.

Run these commands in `studio/` after installing the prerequisites.

```sh
npm run models:q8
npm run dev:q8
```

The first command verifies or fetches the original model files, then runs the [native Rust converter](trellis/examples/quantize.rs) for texture only. This keeps the original structure and shape checkpoints, so occupancy, noise ordering, geometry and UVs stay fixed. It verifies each result against [the Q8 manifest](src/q8.json) before renaming it. Keep about 13 GB free for the original files and Q8 texture checkpoint. Subsequent runs reuse verified files. `npm run dev` still selects the original weights by default. The bundled sample GLB stays the same in both builds. Click **Generate model** to run the selected pipeline.

The texture converter quantizes 215 BF16 linear matrices with row widths divisible by 32. Each block stores 32 signed bytes and one BF16 absolute maximum. The SafeTensors matrix has dtype I8 and its adjacent `.absmax` tensor has one maximum per block. The browser uploads the pair in one buffer. Both WebGPU projection kernels decode four weights at a time with `unpack4x8snorm` and multiply by the block maximum. Accumulation stays in float32. DINO, the decoders, biases and the eight-channel structure input retain their original precision. This format is specific to these SafeTensors files. The loader does not read GGUF.

The experimental `q8-all` profile also quantizes structure and shape, for 644 matrices in total. It can change the hidden side of the model substantially. See the [Scout comparison](benchmarks/README.md#q8-comparison). To reproduce it, use `npm run models:q8-all` then `npm run dev:q8-all`. Allow about 16 GB for the local files.

For public Q8 deployments, run `VITE_MODEL_BASE='' VITE_QUANT=q8 npm run build` and serve `models/tex.q8.safetensors` under `./models/` next to the deployed `index.html`. Vite leaves this 1.37 GB file out of `dist/`. The experimental `VITE_QUANT=q8-all` build also requires `ss.q8.safetensors` and `shape.q8.safetensors` in that directory. Check the host's file size limit. The other checkpoints still come from Hugging Face. The browser checks SHA-256 and caches both sources. A nonempty `VITE_MODEL_BASE` selects a trusted mirror for **all** files and skips browser verification and caching.

## Using the studio

- Pick one visible object on a plain background. A transparent PNG avoids segmentation. If the automatic mask misses details, supply a cutout.
- Begin at 12 steps and seed 42. Lower steps trade reconstruction quality for time. Changing the seed changes the generated object. Turning off **PBR textures** skips the last flow transformer, decoder, UV layout and texture bake.
- The triangle setting is approximate. All settings repair and smooth the surface. **Full mesh** skips edge collapse and can exceed two million triangles. The smaller settings preserve edge connectivity while reducing the triangle count.
- Drag to orbit, scroll to zoom, and right-drag to pan. The three shading modes leave the exported geometry and materials intact. The previous model remains available during a run and after cancellation.
- One view cannot determine the unseen side. Inspect all sides, thin surfaces, seams and detached parts. Repair wraps the surface in a one-voxel shell and fills enclosed cavities. Narrow gaps can close. Check for self-intersections and disconnected pieces before printing.

## Character rigging

Select **Character** after generation, or open the studio URL with `#rig` to try Scout. You can import a local GLB without downloading any TRELLIS weights. The editor needs WebGL 2 and WebAssembly. Only image generation requires WebGPU.

1. Choose an upright, Y-up humanoid with feet apart and arms clear of the torso. Use **Import GLB** or drop the file onto the page. The GLB must have embedded resources and static triangle meshes with at most two million vertices. Remove existing skins, morph targets and instancing first. Compressed assets requiring external decoders are unsupported.
2. Confirm **Facing direction** matches the original file. The character should face the camera after fitting. Changing the direction or selecting **Refit skeleton** starts over. The rigged export faces +Z with its feet at ground level and preserves the original scale.
3. In **Rest pose**, drag markers to adjust the skeleton. Orbit to check joint depth or enter X, Y and Z as percentages of height. Edits mirror across the center by default. **Undo** restores the last joint edit. The current rig stays in memory when switching workspaces until you replace the model or reload.
4. **Smooth** blends up to four bone influences per vertex. **Rigid** uses the closest single influence and may create sharp creases on continuous meshes. Try the five motion clips and check shoulders, hips and elbows from multiple angles.
5. **Export rig** saves the rest skeleton, skin weights, materials and procedural animation clips. **3D model** returns to the static model and static GLB export.

The [Rust fitter](trellis/src/rig.rs) estimates landmarks from horizontal mesh slices, samples a 96³ grid, fills the interior and propagates distances from the bones. [Three.js](src/rig.ts) creates the skeleton, generates in-place motions and samples the soles for vertical foot contact. Fitting is heuristic. Posed limbs, merged surfaces, clothing and unusual anatomy can need correction. There are no finger or facial controls.

## Local motion models

The ordinary web build supports the five built-in clips and **Import BVH**. Both use WebGL 2 and work without WebGPU. Use a Y-up humanoid facing +Z with [Studio bone names](src/rig.ts) or a SOMA standard T-pose. The importer accepts up to 8 MiB, 200 joints including end sites, 1,800 frames and 60 seconds. It maps limb directions, scales hip movement and retains the root path. Check foot contact and transitions. Imported and generated clips may move out of frame or jump at the loop boundary.

To add [UniMate](https://github.com/Friedrich-M/UniMate) locally, install Git and [uv](https://docs.astral.sh/uv/) and run the following commands in `studio/`.

```sh
npm run models:motion
npm run local
```

The [installer](scripts/setup-unimate.mjs) pins the model code, sets up an isolated Python 3.10 environment and verifies the [UniMate v3 checkpoint](https://huggingface.co/Linzhan/UniMate) and [FLAN-T5 base](https://huggingface.co/google/flan-t5-base). Allow 2.18 GB for these files plus Python packages, which vary by platform. No training dataset, Blender or joint annotation service is needed. **UniMate’s released weights are [CC BY-NC 4.0](https://huggingface.co/Linzhan/UniMate/blob/main/LICENSE)**. Review the terms before planning any commercial use.

1. Use the printed `http://127.0.0.1` URL and open **Character**. Fit the character first. Choose UniMate under Add motion. The adapter selects CUDA when PyTorch detects it and CPU otherwise. Use `TRELLIS_MOTION_DEVICE=cpu npm run local` to leave the GPU free.
2. Enter a short action such as “An object waves its right hand.” and choose **Generate motion**. The local server sends the prompt and 17 rest positions to [the adapter](scripts/unimate.py). The image, mesh and textures stay in the browser. The adapter defaults to seed 42 and starts with 60 frames at 30 fps. Only one job runs at a time. Cancel stops the local process.
3. Preview the result, then **Export rig** to embed the extra clip alongside the built-ins. A new take replaces the previous extra clip. Use **Save BVH** to move the selected version of the motion to another machine. Joint adjustments reapply the clip, but a substantial refit merits a new generation.

The API runs only in the local Studio build. A static deployment can import the resulting BVH file from another machine. To try another local model, set `TRELLIS_MOTION_COMMAND` to a trusted executable path and optionally `TRELLIS_MOTION_NAME` before starting motion mode. The executable receives two arguments, a prompt and an absolute output path for a compatible BVH. It must finish within 15 minutes. Its handling of the prompt depends on the executable you select.

For a real end-to-end test, leave motion mode running and run `TRELLIS_MOTION_E2E=http://127.0.0.1:5180 npx playwright test tests/unimate.spec.ts` with its actual port. This checks local access restrictions, runs inference and inspects the exported GLB.

### MotionBricks CPU trial

The [MotionBricks SOMA](https://github.com/NVlabs/motionbricks) experiment runs the FP32 ONNX graph on CPU and needs no CUDA or sample motion clips. Use Git LFS and uv from `studio/` on macOS or Linux.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/motionbricks.git models/motionbricks
GIT_LFS_SKIP_SMUDGE=1 git -C models/motionbricks checkout 54fc563aeaaf819a753d72cc9fdc6713989cdd43
git -C models/motionbricks lfs install --local
git -C models/motionbricks lfs pull --include="motionbricks/assets/onnx/soma/*fp32.onnx,motionbricks/assets/human/*.usd"
uv venv --python 3.10 models/bricks-env
uv pip install --python models/bricks-env/bin/python onnxruntime==1.23.2 usd-core==26.8 numpy==2.2.6 scipy==1.15.3
models/bricks-env/bin/python scripts/try-motionbricks.py
```

In **Character → Import BVH**, open `benchmarks/models/Scout-Bricks-Walk.bvh` or `Scout-Bricks-Run.bvh`. The [trial script](scripts/try-motionbricks.py) generates an initial stride from the SOMA rest skeleton, then uses the model’s own poses to condition each take. It uses experimentally selected pose indices and removes constant horizontal travel. It omits the NVIDIA runtime’s endpoint correction so you can judge raw pose continuity. Expect a small mismatch on repeat. These fixed examples use pose and speed controls. Choose UniMate or Kimodo for text prompts.

#### Animate from a reference photo

After the MotionBricks setup above, install Studio dependencies with `npm ci` and fetch the [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js) model once.

```sh
mkdir -p models/pose
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o models/pose/full.task
echo '5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1  models/pose/full.task' | shasum -a 256 -c -
npm run local
```

Open **Character → Add motion → Reference photo · MotionBricks**. Choose a full-body JPEG, PNG or WebP of one person and click **Generate motion**. Try the [Google pose sample](https://storage.googleapis.com/mediapipe-assets/pose.jpg). Export the GLB to keep the extra clip or save the BVH for reuse.

The browser runs pose detection on CPU. Only 33 world landmarks are sent as pose data to the loopback server. The [adapter](scripts/reference-pose.py) estimates SOMA rotations, then MotionBricks predicts 42 frames at 30 fps from standing toward that goal. A photo supplies no timing, contacts or trajectory. Depth, twist and foot placement are estimates. Check the side view before using the clip in a game. This experimental source requires the local Rust service and produces a one-shot animation.


### MotionPersona CPU trial

[MotionPersona](https://github.com/AIGAnimation/MotionPersona) generates continuous locomotion. Its [checkpoint](https://huggingface.co/myshi/MotionPersona_V1) is CC BY-NC 4.0. The trial uses a separate environment and the existing **Import BVH** option. Run from `studio/` on macOS or Linux.

```sh
git clone https://github.com/AIGAnimation/MotionPersona.git models/MotionPersona
git -C models/MotionPersona checkout ad0388ba16753ac3e43b3dbb83d55f42c29919cd
uv venv --python 3.10 models/persona-env
uv pip install --python models/persona-env/bin/python -r models/MotionPersona/requirements.txt
models/persona-env/bin/python models/MotionPersona/scripts/download_weights.py
models/persona-env/bin/python scripts/try-motionpersona.py
```

Import `benchmarks/models/Scout-Persona.bvh` or `Scout-Persona-Fast.bvh`. Both are 240 frames at 30 fps with forward travel, no foot locking and no block blending. The fast trial commands four leg lengths per second beyond the evaluation speed cap. Check foot contact. Both takes travel out of the fixed camera view and restart abruptly if repeated.

### Loop a UniMate clip

Choose **Text · UniMate**, enter an action such as “Run”, check **Loop**, then choose **Generate motion**. Loop is experimental and off by default. The [native in-betweening comparison](benchmarks/unimate-loops.md) shows how a matched pose can still hide a hitch. It applies to the next generation only. Changing the checkbox leaves the current clip and its exports alone. Save your current take before generating another. Imported BVHs and custom providers keep their original motion.

Studio generates a reference with the prompt, then uses UniMate’s [motion in-betweening](https://github.com/Friedrich-M/UniMate#motion-in-betweening) with the same weights and text embeddings. Studio compares the first and last joint rotations and hip heights of the reference. If all joints differ by less than 25° and hip height changes by less than 0.08 normalized units, it preserves 53 of 59 distinct poses and asks UniMate to generate six recovery keys. A circular Gaussian filter tapers out over the recovery edges, leaving frames 8 through 51 unchanged in rotation. When the stances differ more, the sampler keeps nine distinct poses around the midpoint, generates 50 keys and filters the full period. These are experimental thresholds.

Both standard loop paths remove net horizontal travel and include the closing pose as key 60 at 30 fps (1.97 seconds). Players sampling at a fixed frame rate should play indices 0 through 58 and use the closing key for interpolation. Playing all 60 samples before restarting would hold the same pose for two frames.

Studio inspects the generated motion for a clipped start. A take that begins with both feet high above a stable ending stance can use an extra UniMate pass. Foot height and drift are measured relative to leg length. The adapter uses the final four poses and the first 36 poses to condition a new lead-in. It checks the 3D hip rotation from frame to frame and the closing pose. A rejected lead-in leaves the original take available for normal playback or loop generation. No prompt keywords select this path.

An accepted extension adds 21 keys for a total of 81 keys over 2.67 seconds. Loop mode removes horizontal travel primarily in flight. The preview widens for high jumps. These checks estimate ground contact and continuity. A generated clip can still start in motion or have imperfect foot placement.

The second pass adds inference time and needs no extra model download. Check for uneven timing, sliding feet or floating before exporting. **Save BVH** and **Export rig** include the generated result. Enable repeat playback in the destination player.

### Sword attack comparison

This experiment starts with a 60-frame **UniMate** take on Scout with **Loop** off. The prompt was “A person raises a sword high with their right hand, then swings it down hard in a single powerful diagonal slash.” Save the BVH as `benchmarks/models/Scout-Slash.bvh` and run from Studio.

```sh
models/bricks-env/bin/python scripts/unimate-bricks.py benchmarks/models/Scout-Slash.bvh benchmarks/models/Scout-Slash-Bricks.bvh
```

The adapter selects the high right wrist, cross-body follow-through and final pose from the first take. MotionBricks generates three connected intervals with experimental durations of 17, 17 and 25 frame steps. This heuristic assumes a right-handed cross-body swing on the Studio rig. It is specific to this trial and does not guarantee a downward strike, blade clearance or a seamless loop.

Import each BVH separately on Scout and save the GLBs with matching filenames. Attach the same rigid preview sword to each exported right hand with the following commands.

```sh
node scripts/equip-scout.mjs benchmarks/models/Scout-Slash.glb benchmarks/models/Scout-Slash-Armed.glb
node scripts/equip-scout.mjs benchmarks/models/Scout-Slash-Bricks.glb benchmarks/models/Scout-Slash-Bricks-Armed.glb
```

## Architecture

The browser and native TRELLIS.2 providers share the Rust graph below. The [local service](ARCHITECTURE.md) also runs separate workers for preview geometry, animation and audio. Studio builds without .NET or Blazor.

| Stage | Rust implementation | Work |
| --- | --- | --- |
| Image and conditioning | [image.rs](trellis/src/image.rs), [dino.rs](trellis/src/flow/dino.rs) | Alpha crop, Lanczos resize, normalization, DINOv3 ViT-L/16 |
| Three samplers | [flow.rs](trellis/src/flow.rs), [schedule.rs](trellis/src/flow/schedule.rs) | Structure, shape and material flows, guidance and Euler updates |
| GPU math | [math.rs](trellis/src/math.rs), [shaders](trellis/src/math) | Tiled matrix multiplication, streaming attention, subgroup and portable paths |
| Decoders | [sparse.rs](trellis/src/sparse.rs), [sparse kernels](trellis/src/sparse) | Dense occupancy, sparse 3D convolutions, guided subdivision, dual-grid mesh |
| Repair | [repair.rs](trellis/src/finish/repair.rs) | Distance field, exterior flood fill, marching cubes, bilateral smoothing, topology-preserving simplification |
| Material | [atlas.rs](trellis/src/finish/atlas.rs) | Projected UV charts, seam splitting, sparse six-channel sampling and eight passes of edge dilation |

The worker runs the Rust graph. [The WebGPU host](src/gpu.ts) submits command buffers, reuses scratch allocations and releases checkpoints between stages. [The loader](src/weights.ts) streams SafeTensors into GPU buffers one tensor at a time. Large weights keep the checkpoint precision. Small constants and activations use float32. Rust runs mesh repair on the worker CPU while the GPU samples texture. During baking, [a WebGPU kernel](trellis/src/finish/project.wgsl) searches the original triangles for each covered texel. Rust resolves ties, samples the material voxels and pads the atlas edges. Three.js renders with WebGL 2 and embeds two 2048 × 2048 PNGs in the GLB. Base color uses sRGB. Roughness is in green and metallic in blue in the linear material map. The material renders opaque.

The GPU must expose at least 512 MiB per storage binding. Several GiB of available GPU memory are needed even though only one checkpoint is active. Very dense inputs can exceed device limits. Tests ran on an M4 Max with 64 GiB unified memory. Other GPUs may be slower or run out of memory. Higher-resolution cascade pipelines remain outside this port.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Setup is missing | Check the port. The Vite development site and static build have no local service. Use `npm run local` and open the address in the terminal. |
| The preview works but High detail is unavailable | Enable hardware acceleration in Chrome and restart it. WebGPU needs a 512 MiB storage binding. Choose Quick preview on CPU if the adapter falls short. |
| Installation fails | Check disk space and the service terminal. Run `uv --version`, `git --version` and `curl --version` in the shell that launches Studio. Retry the specific installer after fixing the error. |
| A Q8 file is missing | Use Original or [build the matching pack](#optional-q8-weights). Keep the local mirror and browser cache separate when diagnosing missing files. |
| A clip loses the end of an action | Disable Loop and generate again with the same seed. Try another seed for a different take. Check several repeats before saving. |
| An older tab reports a missing module after an update | Save your takes, reload the tab and retry. Local builds retain older hashed assets for open tabs. Close those tabs before clearing `dist-local/`. |
| A reload interrupted generation | If the local service is still running, use **Recover job** in the same tab. This downloads the result file. It cannot restore scene edits or the session audio list. |

## Verification and hosting

Use Chrome with WebGPU for the full browser tests. Run the model-free checks first. The extended browser test downloads dense weights and can take several minutes.

```sh
npm run check
cargo test --manifest-path server/Cargo.toml
node --test tests/remove-weights.test.mjs
```


```sh
npm test
npm run models
TRELLIS_E2E=1 npm test
npm run build
npm run preview
```

The standard tests check Rust behavior, GPU kernels against scalar references, and the browser viewer. Extended tests also check background removal and full inference on the example. The full run takes several minutes. See [benchmark instructions](benchmarks/README.md) for the browser and reference measurements.

Host `dist/` on HTTPS or localhost. Set the `Cross-Origin-Opener-Policy` header to `same-origin` and `Cross-Origin-Embedder-Policy` to `require-corp` for multithreaded background removal. For a standalone deployment using Hugging Face, build with `VITE_MODEL_BASE='' npm run build`. Local mirror builds expect the checkpoint files under the configured base. The preview server serves the local mirror at `./models/` without copying the weights into `dist/`.

## Refresh the screenshots and example exports

With Local Studio running on the default port, run these commands from `studio/` in another terminal.

```sh
export STUDIO_SCREENSHOTS=http://127.0.0.1:5180
npx playwright test tests/screenshots.spec.ts
TRELLIS_LOCAL_E2E="$STUDIO_SCREENSHOTS" npx playwright test tests/local.spec.ts -g 'TripoSR to Kimodo'
```

The first test captures the five editor views and saves the trimmed shield WAV from the bundled sample. The second requires installed TripoSR and Kimodo workers. It captures the generation panel and writes [Scout running](benchmarks/scout-run.glb) after verifying the rig and loop endpoints.

## Credits

The Rust and WGSL port derives from Todd Tanner's [SpawnDev.ILGPU.ML](https://github.com/LostBeard/SpawnDev.ILGPU.ML) under the [MIT license](../LICENSE.txt). Model weights are separate downloads, subject to the terms on each model card.

- [Microsoft TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) and [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large)
- [DINOv3 ViT-L/16 via timm](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m)
- [U²-Netp ONNX](https://huggingface.co/BritishWerewolf/U-2-Netp)

Additional model references include [TripoSR](https://github.com/VAST-AI-Research/TripoSR), [UniMate weights](https://huggingface.co/Linzhan/UniMate), [Kimodo](https://github.com/nv-tlabs/kimodo), [MotionBricks](https://github.com/NVlabs/motionbricks), [Ming 3.0](https://huggingface.co/mlx-community/Ming-3.0-tts-0.5B-bf16) and [Stable Audio 3 Small SFX](https://huggingface.co/moonbox-dev/stable-audio-3-small-sfx-MLX). Check the encoder and adapter terms as well as those of the main checkpoint.

The [Scout input](public/scout.png) was made with built-in image generation using [this prompt](benchmarks/scout-prompt.txt). The bundled 3D example is a real reconstruction from the Rust browser pipeline.
