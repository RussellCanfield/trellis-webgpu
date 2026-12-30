"""Run one local UniMate take for Studio's known Y-up, +Z, identity-bind rig."""

import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

MODELS = Path(__file__).resolve().parents[1] / "models"
sys.path[:0] = [str(MODELS / "UniMate"), str(MODELS / "Motion")]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["MPLCONFIGDIR"] = str(MODELS / ".matplotlib")

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import torch
from Animation import offsets_from_positions, positions_global
from data_process.utils.motion_features import build_topology_cond
from data_process.utils.skeleton import get_skeleton_diameter
from unimate.inference import sample
from unimate.inference.generate import generate_samples
from unimate.utils.motion_utils import recover_unimate_anim_from_rot

NAMES = "Hips Spine Chest Neck Head LeftArm LeftForeArm LeftHand RightArm RightForeArm RightHand LeftUpLeg LeftLeg LeftFoot RightUpLeg RightLeg RightFoot".split()
LABELS = ["hips", "spine", "chest", "neck", "head"] + [
    f"{side} {part}" for chain in (("upper arm", "forearm", "hand"), ("thigh", "shin", "foot"))
    for side in ("left", "right") for part in chain
]
PARENTS = np.array([-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15])


def condition(joints):
    if joints.shape != (17, 3) or not np.isfinite(joints).all():
        raise ValueError("Expected 17 finite joint positions")
    offsets = offsets_from_positions(joints, PARENTS)
    diameter = get_skeleton_diameter(SimpleNamespace(parents=PARENTS, offsets=offsets))
    if diameter < 1e-7:
        raise ValueError("Degenerate rig")
    scale = 2 / diameter
    rest = (joints - [joints[0, 0], joints[:, 1].min(), joints[0, 2]]) * scale
    rotations = np.tile([1., 0., 0., 0.], (17, 1))
    return build_topology_cond(
        "studio", PARENTS, offsets_from_positions(rest, PARENTS), NAMES, LABELS,
        rest, rotations, rotations, face_joint_idxs=(14, 11), scale_factor=scale,
    )


def missing_takeoff(features, offsets):
    """Require airborne onset and a settled support pose for a lead-in."""
    anim = recover_unimate_anim_from_rot(features, PARENTS, offsets)
    feet = positions_global(anim)[:, [13, 16]]
    # Express displacement in leg lengths so rig size does not choose a path.
    leg = np.linalg.norm(offsets[[12, 13, 15, 16]], axis=1).sum() / 2
    if leg <= 1e-6:
        return False
    support = feet[-4:]
    floor = support[:, :, 1].min()
    elevated = (feet[:3, :, 1].min() - floor) / leg
    drift = np.linalg.norm(np.diff(support, axis=0), axis=-1).max() / leg
    return (elevated > 0.75 and abs(floor) < 0.4 * leg
            and np.ptp(support[:, :, 1]) < 0.25 * leg and drift < 0.1)


def continuous_lead(features, join):
    """Check the new motion and both joins without assuming a turn axis or count."""
    if not np.isfinite(features).all() or not np.array_equal(features[0], features[-1]):
        return False
    anim = recover_unimate_anim_from_rot(features[:join+1], PARENTS, np.zeros((len(NAMES), 3)))
    q = anim.rotations.qs[:, 0, [1, 2, 3, 0]]
    root = Rotation.from_quat(q)
    return (root[1:] * root[:-1].inv()).magnitude().max() < np.deg2rad(35)


@torch.no_grad()
def generate(args, loop, offsets):
    """Use the pinned UniMate sampler for both passes, sharing weights and text embeddings."""
    sample.set_seed(args.seed)
    config = sample.MainConfig.from_json(os.path.join(args.exp_dir, "config.json"))
    device = torch.device(config.sampling.device)
    scale = config.sampling.cfg_scale
    stats = os.path.join(args.exp_dir, "dataset_stats.npy")
    dataset, cases, _ = sample._prepare_cases(args, config, scale, stats, device)
    model = sample.create_model(dataset_config=config.dataset, model_config=config.model)
    diffusion, sampler = sample._build_diffusion(config)
    sample._load_checkpoint(model, args.model_path, config)
    model.to(device).eval()
    _, cond = sample.create_sample_condition(
        config=config, data=dataset, test_case_captions=[case[1:4] for case in cases],
    )
    cond = {k: v.to(device) if torch.is_tensor(v) else v for k, v in cond.items()}
    frames = config.dataset.max_motion_length
    options = dict(
        model=model, cond=cond, device=device, cfg_scale=scale,
        motion_shape=(1, config.dataset.max_joints, config.dataset.feature_len, frames),
        diff_model=config.training.diff_model, diffusion=diffusion, gen_diffusion=sampler,
    )
    def decode(take):
        features = take[0].permute(2, 0, 1) * cond["std"][0] + cond["mean"][0]
        return features.cpu().numpy()

    motion = generate_samples(**options)
    reference = decode(motion)
    if missing_takeoff(reference, offsets):
        # Generate the missing lead-in in a second 60-frame window. The
        # landing supplies four context keys, the flight supplies 36 targets.
        # Keep the entire original take, counting the shared key only once.
        start = 24
        known = torch.zeros_like(motion)
        known[..., :4] = motion[..., -4:]
        known[..., start:] = motion[..., :frames - start]
        keep = torch.ones((1, 1, 1, frames), dtype=torch.bool, device=device)
        keep[..., 4:start] = False
        # An optional attempt must not change the normal sampler's random stream.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.random.default_generator.manual_seed(args.seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(args.seed)
            lead = generate_samples(**options, x1_known=known, keep_mask=keep)
        extended = decode(torch.cat([lead[..., 3:start], motion], dim=-1))
        if continuous_lead(extended, start - 3):
            return extended, False, True
        print("Discarded discontinuous lead-in, continuing with original take.")

    short = False
    if loop:
        # A six-key recovery is only appropriate if the take already returns
        # near its starting stance. Compare joint rotations, not Euler angles.
        ends = reference[[0, -1]]
        anim = recover_unimate_anim_from_rot(ends, PARENTS, np.zeros((len(NAMES), 3)))
        q = anim.rotations.qs
        gap = 2 * np.arccos(np.clip(abs((q[0] * q[1]).sum(axis=-1)), 0, 1))
        short = gap.max() < np.deg2rad(25) and abs(np.diff(ends[:, 0, 1])[0]) < 0.08
        # Place a continuous passage across the sampler boundary. For close
        # endpoints keep frames 4..56. Otherwise give UniMate room to rephase.
        mid, width = frames // 2, 27 if short else 5
        print("UniMate recovery keys:", frames - 2 * width)
        known = torch.zeros_like(motion)
        known[..., :width] = motion[..., mid:mid + width]
        known[..., -width:] = motion[..., mid + 1 - width:mid + 1]
        keep = torch.zeros((1, 1, 1, frames), dtype=torch.bool, device=device)
        keep[..., :width] = keep[..., -width:] = True
        motion = generate_samples(**options, x1_known=known, keep_mask=keep)
        if not torch.equal(motion[..., 0], motion[..., -1]):
            raise ValueError("UniMate did not preserve the loop anchors")
        if short:
            # Restore the original action timing and include a closing key.
            period = torch.roll(motion[..., :-1], mid, dims=-1)
            motion = torch.cat([period, period[..., :1]], dim=-1)
    return decode(motion), short, False


def save_bvh(path, cond, features, loop=False, short=False, aerial=False):
    offsets = cond["tpos_offsets"].copy()
    offsets[0] = cond["tpos_first_frame"][0]
    anim = recover_unimate_anim_from_rot(features, PARENTS, offsets)
    quats = anim.rotations.qs.reshape(-1, 4)[:, [1, 2, 3, 0]]
    rotations = Rotation.from_quat(quats)
    translation = anim.positions[:, 0] - offsets[0]
    if aerial:
        # Keep the supporting ankles above the fitted foot pivot during crouch.
        feet = positions_global(anim)[:, [13, 16], 1].min(axis=1)
        floor = (cond["tpos_first_frame"][[13, 16], 1]).min()
        translation[:, 1] += np.maximum(floor - feet, 0)
    if loop:
        # X/Z are integrated velocities. Even identical anchors can end up
        # meters apart. Remove constant travel, retaining sway and vertical motion.
        travel = translation[-1, [0, 2]] - translation[0, [0, 2]]
        phase = np.linspace(0, 1, len(features))
        if aerial:
            # Remove travel along the jump direction while the feet are
            # airborne. A constant velocity slides the planted landing.
            displacement = np.diff(translation[:, [0, 2]], axis=0)
            progress = np.maximum(displacement @ travel, 0)
            progress *= np.clip((feet[1:] - floor - 0.05) / 0.25, 0, 1)
            if progress.sum() > 1e-8:
                phase = np.r_[0, progress.cumsum() / progress.sum()]
        translation[:, [0, 2]] -= phase[:, None] * travel
        translation[-1, [0, 2]] = translation[0, [0, 2]]
    if loop or aerial:
        # In-betweening can snap where predictions meet the pinned frames.
        # Count the shared endpoint once. For short recoveries taper the
        # existing filter to zero outside the join so the strike stays sharp.
        # Filter rotations as matrices to avoid Euler wrap and quaternion sign changes.
        def smooth(values):
            period = gaussian_filter1d(values[:-1], 1.5, axis=0, mode="wrap")
            if short:
                t = np.arange(len(period))
                weight = np.clip((8 - np.minimum(t, len(period) - t)) / 4, 0, 1)
                period = values[:-1] + weight.reshape((-1,) + (1,) * (values.ndim - 1)) * (period - values[:-1])
            return np.concatenate((period, period[:1]))

        matrices = rotations.as_matrix().reshape(len(features), len(NAMES), 3, 3)
        rotations = Rotation.from_matrix(smooth(matrices).reshape(-1, 3, 3))
        translation = (smooth(translation) if loop else
                       gaussian_filter1d(translation, 1.5, axis=0, mode="nearest"))
    angles = rotations.as_euler("ZXY", degrees=True)
    frames = np.hstack((translation, angles.reshape(len(features), -1)))
    if not np.isfinite(frames).all():
        raise ValueError("Invalid motion")
    with path.open("w") as f:
        def emit(i):
            print("JOINT" if i else "ROOT", NAMES[i], file=f)
            print("{\nOFFSET", *offsets[i], file=f)
            channels = "3" if i else "6 Xposition Yposition Zposition"
            print("CHANNELS", channels, "Zrotation Xrotation Yrotation", file=f)
            children = np.flatnonzero(PARENTS == i)
            for child in children:
                emit(child)
            if not len(children):
                print("End Site\n{\nOFFSET 0 0 0\n}", file=f)
            print("}", file=f)
        print("HIERARCHY", file=f)
        emit(0)
        print("MOTION\nFrames:", len(features), file=f)
        print("Frame Time:", 1/30, file=f)
        np.savetxt(f, frames, fmt="%.8f")


def run(job, output):
    os.chdir(MODELS)  # google/flan-t5-base resolves locally, even offline
    weights = MODELS / "unimate-v3"
    device = os.getenv("TRELLIS_MOTION_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(min(os.cpu_count() or 1, 6))
    cond = condition(np.asarray(job["joints"], dtype=float))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        config = json.loads((weights / "config.json").read_text())
        config["sampling"]["device"] = device
        # The fitted rig has a fixed size, so skip the unused training padding.
        config["dataset"]["max_joints"] = len(NAMES)
        (work / "config.json").write_text(json.dumps(config))
        shutil.copy(weights / "dataset_stats.npy", work)
        np.save(work / "cond.npy", {"studio": cond})
        prompt = job["prompt"].strip()
        args = sample.InferenceArgs(
            exp_dir=tmp, model_path=str(weights / "checkpoints/checkpoint_step_150000.pt"),
            asset=(str(work / "cond.npy"),), prompt=(prompt,),
            batch_size=1, only_save_motion=True, seed=job.get("seed", 42),
        )
        loop = job.get("loop", False)
        features, short, aerial = generate(args, loop, cond["tpos_offsets"])
        save_bvh(output, cond, features, loop, short, aerial)


if __name__ == "__main__":
    run(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]).resolve())
