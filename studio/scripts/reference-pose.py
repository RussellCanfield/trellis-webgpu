"""Estimate a SOMA goal from MediaPipe world landmarks and generate one reach."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

mb = importlib.import_module("try-motionbricks")


def unit(v):
    size = np.linalg.norm(v)
    if size < 1e-5:
        raise ValueError("Ambiguous landmark direction")
    return v / size


def basis(across, up):
    x = unit(across)
    z = unit(np.cross(x, up))
    return np.column_stack([x, np.cross(z, x), z])


def aim(parent, offset, direction):
    return R.align_vectors(unit(direction), unit(parent @ offset))[0].as_matrix() @ parent


def goal(points):
    # Both rigs use anatomical left as +X. SOMA is Y-up and faces +Z.
    p = np.asarray(points) * [1, -1, -1]
    up = (p[11] + p[12] - p[23] - p[24]) / 2
    d = np.tile(np.eye(3), (30, 1, 1))
    d[0] = basis(p[23] - p[24], [0, 1, 0])
    d[1:4] = basis(p[11] - p[12], up)
    d[4:6] = d[3]
    d[6:10] = basis(p[7] - p[8], up)
    for side, arm, leg in [(0, 11, 22), (1, 17, 26)]:
        shoulder, elbow, wrist = p[11+side:17+side:2]
        hip, knee, ankle, heel, toe = p[23+side:33+side:2]
        d[arm-1] = d[3]
        d[arm] = aim(d[3], mb.off[arm+1], elbow - shoulder)
        d[arm+1:arm+5] = aim(d[arm], mb.off[arm+2], wrist - elbow)
        # Use foot heading to resolve twist around the long axis of the leg.
        heading = (toe - heel) * [1, 0, 1]
        foot = basis(np.cross([0, 1, 0], heading), [0, 1, 0])
        d[leg] = aim(foot, mb.off[leg+1], knee - hip)
        d[leg+1] = aim(d[leg], mb.off[leg+2], ankle - knee)
        d[leg+2:leg+4] = foot

    q = d @ mb.bind
    pos = mb.fk(np.zeros((1, 3)), q[None])[0]
    height = max(mb.rest[i, 1, 3] - pos[i, 1] for i in (24, 25, 28, 29))
    return height, q


def generate(points):
    height, target = goal(points)
    root = np.zeros((8, 3))
    root[:4, 1] = mb.rest[0, 1, 3]
    root[4:, 1] = height
    q = np.tile(mb.bind, (8, 1, 1, 1))
    for i, angle in [(11, -78), (17, 78)]:
        q[:4, i:i+5] = R.from_euler("z", angle, degrees=True).as_matrix() @ q[:4, i:i+5]
    q[4:] = target
    q = R.from_euler("y", 90, degrees=True).as_matrix() @ q
    return mb.run(mb.load(), root, q, 12)[3:-3]


if __name__ == "__main__":
    mb.save(Path(sys.argv[2]), generate(json.loads(Path(sys.argv[1]).read_text())))
