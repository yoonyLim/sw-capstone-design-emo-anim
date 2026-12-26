"""Prepare paired acoustic features and 15 Hz upper-body targets from BEAT."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d

from limb_training.config import PROJECT_ROOT, file_hash, read_config, read_jsonl, resolve
from limb_training.speech_features import FPS, speech_features
from limb_training.train_audio_condition import as_float


JOINTS = [*range(1, 13), *range(36, 40)]
RUN = PROJECT_ROOT / "runs/direct_speech"
SPLITS = ("train", "validation", "test")


def indices():
    cache = resolve(read_config(), "cache_root")
    splits, seen = {}, {key: set() for key in ("speaker_id", "recording_id", "audio_path", "motion_path")}
    for split in SPLITS:
        path = cache / f"beat_{split}.jsonl"
        report = json.loads((cache / f"beat_{split}.report.json").read_text())
        if not report["complete"] or not report["full_split"] or file_hash(path) != report["index_sha256"]:
            raise ValueError(f"Invalid motion cache for {split}")
        rows = read_jsonl(path)
        for key, previous in seen.items():
            values = {row[key] for row in rows}
            if previous & values:
                raise ValueError(f"Overlapping {key} in {split}")
            previous.update(values)
        splits[split] = rows
    return cache, splits


def load_pair(row):
    directory = Path(row["cache_directory"])
    meta = json.loads((directory / "metadata.json").read_text())
    if (meta["recipe_id"] != row["recipe_id"] or meta["frames"] != row["cache_frames"]
            or meta["fps"] != 4 * FPS or not row["pair_duration_check_passed"]):
        raise ValueError(f"Unexpected cache metadata for {row['recording_id']}")
    rate, samples = wavfile.read(row["audio_path"])
    audio = speech_features(as_float(samples), rate)
    rotations = np.load(directory / "rotations_6d.npy", mmap_mode="r")
    # Center each target at the center of its audio bin. Low-pass before decimation.
    motion = gaussian_filter1d(rotations[:, JOINTS], sigma=2, axis=0)[2::4]
    if abs(len(audio) - len(motion)) > 2 or not np.isfinite(motion).all() or not np.isfinite(audio).all():
        raise ValueError(f"Invalid pair for {row['recording_id']}")
    count = min(len(audio), len(motion))
    return audio[:count], motion[:count].reshape(count, -1)


def prepare(split, cache, rows):
    pairs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, pair in enumerate(pool.map(load_pair, rows), 1):
            pairs.append(pair)
            if i % 100 == 0:
                print(f"{split}: {i}/{len(rows)} recordings", flush=True)
    path = RUN / f"{split}.npz"
    temp = RUN / f"{split}.tmp.npz"
    np.savez(temp, speech=np.concatenate([item[0] for item in pairs]),
             motion=np.concatenate([item[1] for item in pairs]),
             lengths=np.array([len(item[0]) for item in pairs]),
             recordings=np.array([row["recording_id"] for row in rows]),
             speakers=np.array([row["speaker_id"] for row in rows]),
             joints=JOINTS, fps=FPS, manifest=file_hash(cache / f"beat_{split}.jsonl"),
             features=file_hash(Path(__file__).with_name("speech_features.py")))
    temp.replace(path)
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=SPLITS)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    cache, subsets = indices()
    for name in args.splits:
        prepare(name, cache, subsets[name])
