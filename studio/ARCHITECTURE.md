# Local Studio architecture

One Three.js editor owns assets, materials, rig fitting, retargeting, playback and final export. Each task has its own selector. Changing the animation provider keeps the current mesh. Generating another motion replaces the single extra take, so save a BVH first.

```text
Three.js editor + Rust/WASM rigging
    ├── Sound FX → procedural synth → WAV
    ├── Browser TRELLIS.2 → WebGPU worker → mesh buffers and optional maps
    └── Local jobs → Rust HTTP service on 127.0.0.1
                      └── One active child process and up to eight waiting
                           ├── TripoSR CPU or TRELLIS.2 wgpu → static GLB
                           ├── UniMate or Kimodo MLX → humanoid BVH
                           ├── Stable Audio 3 Small SFX MLX → stereo WAV
                           ├── Ming 3.0 dense MLX → speech WAV
                           ├── MotionBricks → BVH from 33 landmarks
                           └── Install or remove known checkpoint files
```

## Runtime boundaries

- **Static deployment** uses the [browser worker](src/inference.worker.ts) and [WebGPU host](src/gpu.ts). It has no API dependency. Built-in clips and local GLB/BVH import remain available without downloading weights.
- **Local deployment** serves the desktop build and [API](server/src/main.rs) from one loopback origin. The editor reads [the catalog](src/local.ts), remembers choices per origin, and presents compatible installed options. Browser TRELLIS.2 reads a local mirror. The native binary shares dense checkpoints and the [Rust graph](trellis/src/lib.rs) through a [wgpu host](trellis/src/gpu/native.rs). It uses fixed benchmark settings. Browser jobs bypass the service queue.
- **Inputs** pass through [image preparation](src/image.ts) in the editor. Local workers receive a PNG, a JSON motion request, landmarks, a sound description with duration and seed, or a voice request. Model adapters are fixed commands. Only the operator can configure a custom executable via the environment. That executable is trusted with the prompt. Browser requests cannot choose an executable, file path or download URL.
- **Results** are checked for size and container headers before publication. [GLB import](src/geometry.ts) and [BVH retargeting](src/motion.ts) validate the contents in the editor. TripoSR supplies vertex colors. TRELLIS.2 supplies UVs and materials. Local results can be downloaded after a tab reload using the pending job ID in session storage. This recovers a file, not the scene.
- **Looping** is optional. UniMate uses a second inference pass. Kimodo uses the MLX package's cycle selection and seam processing. No provider is selected by matching prompt text. A smooth boundary cannot establish that a take contains the complete action. See [the seed comparison](benchmarks/local.md).

## API v1

| Request | Contract |
| --- | --- |
| GET /api/v1/models | IDs, tasks, runtime labels, loop method, platform support, file presence and approximate full weight sizes |
| POST /api/v1/installs | JSON with provider and optional remove boolean. Starts a queued maintenance job. |
| POST /api/v1/jobs | PNG with X-Studio-Provider set to triposr or native, or JSON with provider, prompt and motion fields, SFX duration and seed, or Ming speaker, language and optional style |
| GET /api/v1/jobs/{id} | Provider, phase, maintenance flag and failure message |
| GET /api/v1/jobs/{id}/result | Completed GLB, BVH or WAV |
| DELETE /api/v1/jobs/{id} | Request cancellation of queued or running inference |

The service checks Host and requires the same Origin on writes. It serves an explicit list of weight files. Leave it on loopback. There is no remote authentication. Workers run in isolated job directories with a 15-minute execution deadline. Installers get two hours and cannot be interrupted through the API. The service removes job inputs after processing and expires completed jobs after 24 hours while running. Job IDs do not survive a service restart. Exports saved by the user are independent.

## Limits and follow-up

Catalog sizes exclude dependencies and do not subtract cached files. Runtime detection checks paths and platform, not available GPU memory. Errors include a phase and a message, with detailed diagnostics in the service terminal. Recovery does not persist an entire project. Test hardware beyond the M4 Max before recommending defaults by machine size. Keep static WebGPU available while comparing native shader precision and execution time. See [setup](README.md) and [measurements](benchmarks/local.md).
