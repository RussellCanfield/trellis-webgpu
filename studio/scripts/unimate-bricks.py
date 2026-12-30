"""Experimental two-stage take. Input is exactly scripts/unimate.py's 17-joint BVH."""
import importlib
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

mb = importlib.import_module("try-motionbricks")
parents = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15]
source = [0, 1, 1, 2, 3, 3, 4, 4, 4, 4, 2, 5, 6, 7, 7, 7, 2, 8, 9, 10, 10, 10, 11, 12, 13, 13, 14, 15, 16, 16]


def convert(path):
    header, body = path.read_text().split("Frame Time:")
    offsets = np.array([row.split() for row in re.findall(
        r"(?:ROOT|JOINT) \w+\s*\{\s*OFFSET ([^\n]+)", header)], float)
    a = np.loadtxt(body.splitlines()[1:])
    if offsets.shape != (17, 3) or a.shape != (60, 54) or not np.isfinite(a).all():
        raise ValueError("Expected a 60-frame Studio UniMate take")
    world = R.from_euler("ZXY", a[:, 3:].reshape(-1, 3), degrees=True).as_matrix().reshape(60, 17, 3, 3)
    for j in range(1, 17):
        world[:, j] = world[:, parents[j]] @ world[:, j]
    # Convert Scout's A-pose to the SOMA bind frame before applying world rotations.
    d = world[:, source].copy()
    for j in (11, 12, 17, 18, 22, 23, 26, 27):
        correction = R.align_vectors(offsets[source[j]+1], mb.off[j+1])[0].as_matrix()
        d[:, j] = d[:, j] @ correction
        if j in (12, 18):
            d[:, j+1:j+4] = d[:, j+1:j+4] @ correction
    turn = R.from_euler("y", 90, degrees=True).as_matrix()
    root = a[:, :3] * mb.rest[0, 1, 3] / offsets[0, 1]
    root[:, 1] += mb.rest[0, 1, 3]
    return root @ turn.T, turn @ d @ mb.bind


def complete(root, q, steps):
    model = mb.load()
    # Each bridge uses the last four predicted poses and four source goal poses.
    # Keep one copy of each join. No blending or hand-keyed attack.
    # Anchor the wind-up and cross-body follow-through even when the source
    # moves faster than the minimum 17-frame MotionBricks interval.
    wrist = mb.fk(root, q)[:, 19] - root
    peak = 4 + np.argmax(wrist[4:25, 1])
    across = peak + 4 + np.argmin(wrist[peak+4:43, 2])
    anchors = [peak, across, 59]
    print("Source keyframes", anchors)
    context = np.zeros(4, int)
    r, rot = root[context], q[context]
    chunks = []
    for tokens, end in zip(steps, anchors, strict=True):
        goal = np.clip(np.arange(end - 1, end + 3), 0, len(root) - 1)
        raw = mb.run(model, np.concatenate([r, root[goal]]), np.concatenate([rot, q[goal]]), tokens)
        bridge = raw[3:-3]
        chunks.append(bridge[1:] if chunks else bridge)
        r, rot = bridge[-4:, :3], mb.decode(bridge[-4:])
    return np.concatenate(chunks)


if __name__ == "__main__":
    root, q = convert(Path(sys.argv[1]))
    steps = [int(x) for x in sys.argv[3:]] or [6, 6, 8]
    if sum(t * 4 - 7 for t in steps) != 59 or min(steps) < 6:
        raise ValueError("Choose three intervals covering 59 steps, minimum 6 tokens each")
    mb.save(Path(sys.argv[2]), complete(root, q, steps))
