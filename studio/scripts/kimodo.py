"""Kimodo MLX v0.3.0. Retain the native 77-joint skeleton for Studio's BVH reader."""
import json
import sys
from pathlib import Path

import numpy as np
from kimodo_mlx.cycles import finish
from kimodo_mlx.pipeline import Pipeline


def generate(pipe, job, output):
    loop = job.get("loop", False)
    clip = pipe.generate(job["prompt"], duration=job.get("duration", 4),
                         seed=job.get("seed", 42), steps=50)
    stats = {}
    if loop:
        # Use the MLX package's cycle selection and velocity closure, with
        # already-local BVH tracks (no target-rig hierarchy conversion).
        local = clip["local_rot_mats"]
        root, rotations, contacts, stats = finish(
            clip["root_positions"], dict(enumerate(local.swapaxes(0, 1))),
            clip["foot_contacts"], loop=True, in_place=True,
        )
        clip.update(root_positions=root, local_rot_mats=np.stack(list(rotations.values()), axis=1),
                    foot_contacts=contacts)
    pipe.save(clip, output)
    print(json.dumps({**pipe.load, **pipe.last, **stats}), flush=True)


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text())
    base = Path(__file__).resolve().parents[1] / "models/kimodo"
    generate(Pipeline(models_dir=base, text_encoder="qwen"), job, Path(sys.argv[2]))
