"""Build five endpoint activity targets for each matched BEAT recording on CPU.

python -m limb_training.part_targets train validation
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.embedding_evidence import strength
from limb_training.geometry import forward_kinematics, rotation_6d_to_matrix
from limb_training.speech_pairs import FPS, SPLITS, indices
from limb_training.train_emotional_direct import DEFAULT_DIR, conditions


OUT = PROJECT_ROOT / "runs/limb_specific/targets"
PARTS = ("torso", "right_arm", "left_arm", "right_leg", "left_leg")
ENDPOINTS = ("Head", "RightHand", "LeftHand", "RightFoot", "LeftFoot")
SKELETON = PROJECT_ROOT / "assets/skeletons/beat_skeleton.json"


def _rig():
    joints = json.loads(SKELETON.read_text(encoding="utf-8"))["joints"]
    names = [j["name"] for j in joints]
    tips = [names.index(name) for name in ENDPOINTS]
    required = set()
    for idx in tips:
        while idx >= 0:
            required.add(idx)
            idx = joints[idx]["parent"]
    order = sorted(required)
    if len(joints) != 75 or order[0] != 0 or names[0] != "Hips":
        raise ValueError("Unexpected BEAT skeleton")
    parents = [-1] + [order.index(joints[i]["parent"]) for i in order[1:]]
    offsets = torch.tensor([joints[i]["offset"] for i in order], dtype=torch.float64) * .01
    return order[1:], parents, offsets, [order.index(i) for i in tips]


LOCAL, PARENTS, OFFSETS, TIPS = _rig()


@torch.inference_mode()
def _positions(local):
    if local.ndim != 3 or local.shape[1:] != (len(LOCAL), 6) or len(local) < 2 or not np.isfinite(local).all():
        raise ValueError("Expected finite local 6D rotations and at least two frames")
    matrix = rotation_6d_to_matrix(torch.as_tensor(local, dtype=torch.float64, device="cpu"))
    root = torch.eye(3, dtype=matrix.dtype).expand(len(matrix), 1, 3, 3)
    rotations = torch.cat([root, matrix], dim=1)
    return forward_kinematics(rotations[None], OFFSETS, PARENTS)[0, :, TIPS].numpy()


def _summary(positions):
    # One utterance at a time so the last-to-first jump between files is excluded.
    speed = np.linalg.norm(np.diff(positions, axis=0), axis=-1).mean(axis=0) * FPS
    spread = np.sqrt(positions.var(axis=0).sum(axis=-1)) * 1000
    return dict(speed=speed, spread_mm=spread, strength=strength(speed, spread))


def describe(full_motion):
    """Summarize one [T,75,6] recording at 15 Hz, using an identity root and no translation."""
    motion = np.asarray(full_motion)
    if motion.ndim != 3 or motion.shape[1:] != (75, 6):
        raise ValueError("Expected a single [T, 75, 6] recording at 15 Hz")
    return _summary(_positions(motion[:, LOCAL]))


def _load(job):
    row, start, stop = job
    directory = Path(row["cache_directory"])
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if (meta["recipe_id"] != row["recipe_id"] or meta["frames"] != row["cache_frames"]
            or meta["fps"] != FPS * 4 or not row["pair_duration_check_passed"]):
        raise ValueError(f"Unexpected cache metadata for {row['recording_id']}")
    raw = np.load(directory / "rotations_6d.npy", mmap_mode="r")
    if raw.shape != (meta["frames"], 75, 6) or not 0 <= start < stop <= len(raw[2::4]):
        raise ValueError(f"Invalid crop for {row['recording_id']}")
    # Filter across time only, within this WAV, before the audited 15 Hz crop.
    local = gaussian_filter1d(raw[:, LOCAL], sigma=2, axis=0)[2::4][start:stop]
    return _positions(local)


def prepare(split, rows, workers=3):
    cache = conditions(split)
    jobs = []
    for i, j in enumerate(cache["indices"]):
        row = rows[j]
        if row["recording_id"] != cache["recordings"][i] or row["speaker_id"] != cache["speakers"][i]:
            raise ValueError("Misaligned conditions and motion files")
        jobs.append((row, cache["starts"][i], cache["stops"][i]))
    summaries = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, pos in enumerate(pool.map(_load, jobs), start=1):
            summaries.append(_summary(pos))
            if i % 100 == 0:
                print(f"{split} {i}/{len(jobs)}", flush=True)
    arrays = {k: np.stack([s[k] for s in summaries]) for k in ("speed", "spread_mm", "strength")}
    for k, value in arrays.items():
        if value.shape != (len(jobs), 5) or not np.isfinite(value).all():
            raise ValueError(f"Malformed {k} for {split}")
        print(split, k, value.shape, "mean", value.mean(0).round(6), "std", value.std(0).round(6), flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    temp = OUT / f"{split}.tmp.npz"
    np.savez(temp, **arrays, parts=PARTS, endpoints=ENDPOINTS, fps=FPS,
             condition_sha256=file_hash(DEFAULT_DIR / f"{split}.npz"),
             skeleton_sha256=file_hash(SKELETON), split=split,
             **{k: cache[k] for k in ("recordings", "speakers", "starts", "stops")})
    temp.replace(OUT / f"{split}.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=SPLITS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    _, subsets = indices()
    for split in args.splits:
        prepare(split, subsets[split], args.workers)
