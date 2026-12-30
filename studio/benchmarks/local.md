# Local Studio trials on Apple M4 Max

30 December 2026 · 64 GiB unified memory. These are feasibility trials on one development machine. Weight sizes are decimal GB and exclude Python environments, source and browser runtime files. Timings vary with contention and caches.

## Image to 3D

| Scout path | Time | Triangles | Surface |
| --- | ---: | ---: | --- |
| TripoSR CPU, repeat editor run | 6.0 s | 52,664 | Vertex colors |
| [TRELLIS.2 WebGPU baseline](rust.json) | 148.00 s | 300,000 | UVs and 2K PBR |
| TRELLIS.2 native wgpu on Metal | 301.25 s | 300,000 | UVs and 2K PBR |

TripoSR used six CPU threads, a 160³ density grid and marching cubes. First direct process run took 16.73 s. The bundled TripoSR chair and flamingo cutouts produced 32,272 and 17,696 triangles in 6.89 and 6.86 s. Only Scout was checked in the editor for color, orientation, rigging and animated export. TripoSR is a lighter preview option. It omits the TRELLIS.2 repair and material pipeline. Lower-memory hardware still needs testing.

The two dense runs used the same Scout cutout, seed 42, 512 px, 12 steps, repair, smoothing, simplification and two 2048² maps. The browser timing includes export. Native wall time includes PNG decoding through GLB creation and excludes compilation. Other tests ran concurrently during parts of the native trial. Native uses portable shaders without subgroup or shader-f16 optimizations. The browser path also decodes the image via canvas. The runs produced 3,611 native vs 3,612 browser shape tokens. These are comparable settings, not identical geometry or a controlled runtime speed comparison.

The native GLB had 183,026 vertices. The [inspector](../scripts/inspect-glb.mjs) found zero boundary, nonmanifold or inconsistently oriented edges after welding UV seams, zero collapsed UV triangles and both expected maps. This does not rule out self-intersections. Studio reopened the result. Keep WebGPU as the default detailed path.

## Kimodo and UniMate

The independent [Kimodo MLX 0.3.0 port](https://pypi.org/project/kimodo-mlx/0.3.0/) used SOMA RP v1.2 with Qwen3 Embedding 0.6B and the adapter. The three main weight files total 2.395 GB. The full local asset set is about 2.41 GB. A cold three-second dance took 4.46 s including process startup, with a reported process peak footprint of 2.98 GB. The warmed four-second trials took 1.95–2.07 s for generation alone at 50 steps. Web requests start a fresh worker each time.

[Twenty generations](kimodo.json) produced BVHs. Each unlooped take contained 120 keys. The MLX package selects a section and blends the seam during loop export. Duration below is (keys − 1) / 30.

| Prompt | Seed 42 loop | Seed 43 loop |
| --- | ---: | ---: |
| Run | 0.67 s | 0.67 s |
| Backflip | 0.40 s | 3.37 s |
| Dance with a spin | 3.77 s | 3.77 s |
| Diagonal sword slash | 3.43 s | 1.70 s |
| Standing left-hand wave | 0.73 s | 3.77 s |

The results measure retention and file validity. They do not score prompt fidelity or prove seamless foot contact. A backflip can lose nearly the whole action. Try a different seed or disable Loop for the full take. Studio retargeted Kimodo dance and run onto Scout and exported 18 tracks. The TripoSR rig preserved vertex colors, skin attributes and matching loop endpoints. UniMate on CPU also passed the dance-with-a-spin loop and one-shot export test. The loop reached preview in 27.1 s. Its two-pass 60-key test differs from Kimodo's timing window. See [UniMate loop trials](unimate-loops.md).

## Reproduce

From studio/ after installing the corresponding weights via **Setup**, run the following commands. The native executable expects an RGBA8 cutout. Keep the local service running for Playwright.

```sh
mkdir -p test-results
models/tripo/env/bin/python scripts/triposr.py public/scout.png test-results/tripo.glb
npm run build:native
time trellis/target/release/trellis-native public/scout.png test-results/native.glb
node scripts/inspect-glb.mjs test-results/native.glb
models/kimodo-env/bin/python scripts/benchmark-kimodo.py
TRELLIS_LOCAL_E2E=http://127.0.0.1:5180 npx playwright test tests/local.spec.ts
TRELLIS_MOTION_E2E=http://127.0.0.1:5180 npx playwright test tests/unimate.spec.ts -g 'dance with a spin'
```

## Stable Audio 3 Small SFX

Apple M4 Max, 64 GiB. [Moonbox 8-bit MLX](https://huggingface.co/moonbox-dev/stable-audio-3-small-sfx-MLX) at revision `d653d0f82e88b592faf0d73f50c5bfda1289c413`, 8 steps, seed 11. Each row is one separate worker execution in order, including model load and WAV encoding. The first process had a cold start. Later processes can benefit from cached files and compiled shaders. These are examples, not throughput estimates.

| Stereo WAV | Clip length | Wall time | Peak process footprint |
| --- | ---: | ---: | ---: |
| [Sword on shield](../public/shield.wav) | 3 s | 2.20 s | 1.40 GB |
| [Laser](sfx/laser.wav) | 2 s | 0.52 s | 1.60 GB |
| [Rain and thunder](sfx/rain.wav) | 6 s | 0.43 s | 1.58 GB |

The two short cues have distinct attacks and tails. The storm emphasizes thunder over individual raindrops. The [worker](../scripts/sfx.py) peak-normalizes each clip to 94% before converting to stereo PCM16. Set relative gain in the game mix. To reproduce from studio/ after installation, pass the JSON file and output WAV path to `models/sfx-env/bin/python scripts/sfx.py`. See [trial requests](sfx/requests.json).
