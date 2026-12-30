"""Generate two continuous, unblended MotionPersona BVHs for Studio's importer."""
from pathlib import Path
import hashlib
import os
import sys
import time

import numpy as np
import torch

studio = Path(__file__).resolve().parents[1]
repo = studio / 'models/MotionPersona'
os.environ.setdefault('MPLCONFIGDIR', str(studio / 'models/.matplotlib'))
sys.path.insert(0, str(repo))

from evaluation.archive import write_bvh
from evaluation.cases import Case, load_bodies, own_body
from evaluation.engine import Engine
from evaluation.heads import load_bundle, make_head
from evaluation.route import Route


def main():
    checkpoints = repo / 'checkpoints'
    for name, expected in [
        ('codec.ckpt', '210b9e65ceadb9d23b548b2e684def7c948eef202655a98190a9aa0329182a5c'),
        ('prior.ckpt', '43792210c56b6d1d12afa7b9934ea53b2ee3e71d25f736656f5ba24860e24d82'),
    ]:
        if hashlib.sha256((checkpoints / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Unexpected MotionPersona checkpoint: {name}')

    torch.set_num_threads(4)
    data = repo / 'data'
    bodies = load_bodies(data / 'bodies/bodies.csv')
    case = Case('p02', own_body('p02', bodies), 'neutral', 0)
    bundle = load_bundle(str(checkpoints / 'prior.ckpt'), device='cpu', ema=True,
                         steps=2, hist_guidance=1., tpose_dir=data / 'skeleton')
    dest = studio / 'benchmarks/models'
    dest.mkdir(parents=True, exist_ok=True)
    for fast in (False, True):
        route = Route.load(str(data / 'eval/switch_traj.npz'))
        caps = data / 'eval/speed_caps.csv'
        if fast:
            # Deliberate extrapolation beyond the evaluation route's speed cap.
            caps = None
            route.speed[:] = 4.0
            route.xz[:, 1] = np.arange(route.n) * 4.0 / route.fps
        engine = Engine(bundle, make_head(bundle), route, data / 'eval/canonical',
                        caps_csv=caps, bodies=bodies, hop=12, n_frames=240, batch_size=1, blend=0)
        start = time.perf_counter()
        result, = engine.run([case])
        elapsed = time.perf_counter() - start
        name = 'Scout-Persona-Fast' if fast else 'Scout-Persona'
        write_bvh(dest / (name + '.bvh'), bundle.T_pose, result.skel_offset, result.quats, result.root)
        speed = np.diff(result.root[:, 2]).mean() * route.fps
        print(f'{name}: {speed:.2f} m/s, {elapsed:.2f}s inference for {len(result.root)} frames')


if __name__ == '__main__':
    main()
