"""MotionBricks SOMA CPU trial. Generate in-place BVHs from the model's own poses."""

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pxr import Usd, UsdSkel
from scipy.spatial.transform import Rotation as R

studio = Path(__file__).resolve().parents[1]
D = studio / "models/motionbricks/motionbricks/assets/onnx/soma"
names = json.loads((D / "soma_n1.json").read_text())["joint_names"]

# Read the USD rest transforms in hierarchy order. USD stores row vectors.
stage = Usd.Stage.Open(str(D.parents[1] / "human/soma_base_skel_minimal_no_root.usd"))
s = next(UsdSkel.Skeleton(p) for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton))
world = {}
parents = []
for path, tr in zip(s.GetJointsAttr().Get(), s.GetRestTransformsAttr().Get()):
    parent, _, name = path.rpartition("/")
    world[path] = world.get(parent, np.eye(4)) @ np.array(tr).T
joints = {path.split("/")[-1]: path for path in world}
for name in names:
    parent = joints[name].rpartition("/")[0]
    while parent and parent.split("/")[-1] not in names:
        parent = parent.rpartition("/")[0]
    parents.append(names.index(parent.split("/")[-1]) if parent else -1)
parents = np.array(parents)
rest = np.stack([world[joints[n]] for n in names])
rest[:, :3, 3] /= 100
bind = rest[:, :3, :3]
off = rest[:, :3, 3] - rest[parents, :3, 3]


def load():
    s = ort.SessionOptions()
    s.intra_op_num_threads = 4
    t = time.time()
    m = ort.InferenceSession(
        str(D / "mmm_v6_soma_fp32.onnx"),
        sess_options=s,
        providers=["CPUExecutionProvider"],
    )
    print("Model load (s)", time.time() - t)
    return m


def decode(a):
    # Restore orthonormal axes from the first two predicted rotation columns.
    v = a[:, 92:272].reshape(-1, 30, 2, 3)
    unit = lambda d: d / np.linalg.norm(d, axis=-1, keepdims=True)
    x = unit(v[:, :, 0])
    z = unit(np.cross(x, v[:, :, 1]))
    y = np.cross(z, x)
    return np.stack([x, y, z], -1)


def fk(root, q):
    p = np.zeros((len(root), 30, 3))
    p[:, 0] = root
    d = q @ bind.transpose(0, 2, 1)
    for i, j in enumerate(parents[1:], 1):
        p[:, i] = p[:, j] + d[:, j] @ off[i]
    return p


def run(m, root, q, tokens):
    # Four context and four target poses. The last velocity in each group is unknown.
    x = {
        i.name: np.zeros(
            [1, *i.shape[1:]], np.float32 if "float" in i.type else np.int32
        )
        for i in m.get_inputs()
    }
    x["allowed_pred_num_tokens"][0, tokens - 6] = 1
    p = fk(root, q)
    across = p[:, 26] - p[:, 22]
    ang = np.arctan2(across[:, 2], -across[:, 0])
    x["global_root_values"][0] = np.column_stack([root, np.cos(ang), np.sin(ang)])
    x["has_global_root_values"][:] = 1
    x["local_root_values"][0, :, :3] = (
        np.diff(
            np.column_stack([np.unwrap(ang), root[:, [0, 2]]]),
            axis=0,
            append=np.zeros((1, 3)),
        )
        * 30
    )
    x["local_root_values"][0, [3, 7], :3] = 0
    x["local_root_values"][0, :, 3] = root[:, 1]
    x["has_local_root_values"][:] = [1, 1, 1, 0] * 2
    x["has_local_poses"][:] = 1
    x["local_poses"][0] = np.column_stack(
        [
            (p[:, 1:] - root[:, None, :] * [1, 0, 1]).reshape(8, -1),
            q.transpose(0, 1, 3, 2)[:, :, :2, :].reshape(8, -1),
        ]
    )
    start = time.time()
    a, b = m.run(None, x)
    print("ms", round((time.time() - start) * 1e3), b)
    if not np.isfinite(a).all() or b[0] != tokens:
        raise ValueError("Invalid MotionBricks output")
    return a[0, : 4 * tokens]


def seed(m, v, tokens=16):
    t = np.r_[-3:1, tokens * 4 - 7 : tokens * 4 - 3]
    root = np.column_stack([t * v / 30, np.tile([1.0, 0], (8, 1))])
    q = np.tile(bind, (8, 1, 1, 1))
    for i, a in [(11, -78), (17, 78)]:
        q[:, i : i + 5] = (
            R.from_euler("z", a, degrees=True).as_matrix() @ q[:, i : i + 5]
        )
    q = R.from_euler("y", 90, degrees=True).as_matrix() @ q
    return run(m, root, q, tokens)


def cycle(m, a, mid, v, tokens):
    # Anchor one gait phase at both ends, displaced by one stride along +X.
    # The model includes three boundary frames at each end outside the requested span.
    idx = np.r_[mid - 3 : mid + 1, mid : mid + 4]
    root = a[idx, :3].copy()
    root -= root[3] * [1, 0, 1]
    root[4:, 0] += v * (4 * tokens - 7) / 30
    return run(m, root, decode(a)[idx], tokens)[3:-3]


def save(path, a):
    # Remove bind rotations, convert +X to Studio +Z, subtract uniform travel.
    # Keep the raw timing and angular mismatch for evaluation.
    q = decode(a) @ bind.transpose(0, 2, 1)
    q[:, 1:] = q[:, parents[1:]].transpose(0, 1, 3, 2) @ q[:, 1:]
    q[:, 0] = R.from_euler("y", -90, degrees=True).as_matrix() @ q[:, 0]
    root = a[:, [2, 1, 0]].copy()
    root[:, 0] *= -1
    root[:, [0, 2]] -= np.linspace(0, 1, len(a))[:, None] * (
        root[-1, [0, 2]] - root[0, [0, 2]]
    )
    rot = (
        R.from_matrix(q.reshape(-1, 3, 3))
        .as_euler("ZXY", degrees=True)
        .reshape(len(a), -1)
    )
    print(
        "end gap degrees",
        np.degrees(R.from_matrix(q[-1] @ q[0].transpose(0, 2, 1)).magnitude()).max(),
    )
    with path.open("w") as f:

        def joint(i):
            print("JOINT" if i else "ROOT", names[i], file=f)
            print("{\nOFFSET", *(off[i] if i else rest[0, :3, 3]), file=f)
            print(
                "CHANNELS",
                "3" if i else "6 Xposition Yposition Zposition",
                "Zrotation Xrotation Yrotation",
                file=f,
            )
            children = np.flatnonzero(parents == i)
            for j in children:
                joint(j)
            if not len(children):
                print("End Site\n{\nOFFSET 0 0 0\n}", file=f)
            print("}", file=f)

        print("HIERARCHY", file=f)
        joint(0)
        print("MOTION\nFrames:", len(a), file=f)
        print("Frame Time:", 1 / 30, file=f)
        np.savetxt(f, np.column_stack([root, rot]), fmt="%.8f")


def main():
    dest = studio / "benchmarks/models"
    dest.mkdir(parents=True, exist_ok=True)
    model = load()
    # Bootstrap from an arms-down SOMA pose. No motion samples are needed.
    initial = seed(model, 1.5)
    # Fixed trial prompts: speed in m/s, number of tokens, pose index.
    # These two indices were selected experimentally for Scout.
    for name, speed, tokens, index in [("Walk", 1.5, 10, 24), ("Run", 3.1, 7, 11)]:
        reference = cycle(model, initial, 24, speed, tokens)
        motion = cycle(model, reference, index, speed, tokens)
        save(dest / f"Scout-Bricks-{name}.bvh", motion)


if __name__ == "__main__":
    main()
