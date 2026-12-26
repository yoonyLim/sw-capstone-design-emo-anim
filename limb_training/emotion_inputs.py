"""Align Direct pairs with verified BEAT labels and frozen speech emotion embeddings."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.speech_pairs import FPS, JOINTS, RUN, SPLITS, indices
from limb_training.train_audio_condition import (
    CLIP_SAMPLES, EMOTIONS, RATE, as_float, clip_starts, extract_split,
    features, load_model, report_json, verified_splits,
)


DEFAULT_DIR = PROJECT_ROOT / "runs/emotional_direct/conditions"
CHECKPOINT = PROJECT_ROOT / "runs/limb_audio_20261212/audio_condition.pt"


def _match(rows, recordings, speakers, lengths):
    """Map labels by ID and crop to whole 15 Hz bins within the annotation."""
    if not (len(recordings) == len(speakers) == len(lengths)):
        raise ValueError("Mismatched recording counts")
    verified = {row["recording_id"]: row for row in rows}
    if len(verified) != len(rows) or len(set(recordings)) != len(recordings):
        raise ValueError("Duplicate recording in alignment")
    idx = np.array([i for i, name in enumerate(recordings) if name in verified], dtype=np.int64)
    if len(idx) != len(verified):
        raise ValueError("Missing verified recording in Direct pairs")
    labels, starts, stops = [], [], []
    for i in idx:
        row = verified[recordings[i]]
        if row["speaker_id"] != speakers[i] or len(row["intervals"]) != 1:
            raise ValueError(f"Speaker or annotation interval mismatch for {recordings[i]}")
        if not 0 <= row["emotion_id"] < len(EMOTIONS):
            raise ValueError(f"Invalid emotion ID for {recordings[i]}")
        begin, end = row["intervals"][0]
        start = max(0, math.ceil(begin * FPS))
        stop = min(int(lengths[i]), math.floor(end * FPS))
        if start >= stop:
            raise ValueError(f"No verified bins for {recordings[i]}")
        starts.append(start)
        stops.append(stop)
        labels.append(row["emotion_id"])
    labels = np.asarray(labels, dtype=np.int64)
    return {
        "recordings": recordings[idx], "speakers": speakers[idx], "indices": idx,
        "starts": np.asarray(starts, dtype=np.int64), "stops": np.asarray(stops, dtype=np.int64),
        "labels": labels, "oracle": np.eye(len(EMOTIONS), dtype=np.float32)[labels],
    }


def alignment(split):
    """Return matched recording metadata in Direct archive order without reading WAV files."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split}")
    cache, direct = indices()
    verified, _ = verified_splits()
    with np.load(RUN / f"{split}.npz") as data:
        recordings, speakers = data["recordings"], data["speakers"]
        if (str(data["manifest"]) != file_hash(cache / f"beat_{split}.jsonl")
                or int(data["fps"]) != FPS or data["joints"].tolist() != JOINTS
                or str(data["features"]) != file_hash(Path(__file__).with_name("speech_features.py"))
                or recordings.tolist() != [r["recording_id"] for r in direct[split]]
                or speakers.tolist() != [r["speaker_id"] for r in direct[split]]):
            raise ValueError(f"Stale Direct pairs in {split}")
        result = _match(verified[split], recordings, speakers, data["lengths"])
        by_id = {row["recording_id"]: row for row in verified[split]}
        for i in result["indices"]:
            verified_row = by_id[recordings[i]]
            if any(verified_row[key] != direct[split][i][key] for key in
                   ("audio_path", "motion_path", "cache_directory", "recipe_id")):
                raise ValueError(f"Source mismatch for {recordings[i]}")
    return result


@torch.inference_mode()
def pooled_hidden(vectors, model, payload):
    """Use frozen hidden features, not the emotion scores or the clip labels."""
    model.eval()
    x = ((torch.as_tensor(vectors) - payload["mean"]) / payload["scale"]).clamp(-8, 8)
    pooled = model[:-1](x).mean(dim=-2).numpy()
    if pooled.shape[-1] != 64 or not np.isfinite(pooled).all():
        raise ValueError("Invalid emotion embedding")
    return pooled


def standardize_hidden(x, mean, scale):
    """Use the fixed recording-level training distribution on every split."""
    if not (np.isfinite(x).all() and np.isfinite(mean).all() and np.isfinite(scale).all()
            and (scale > 0).all()):
        raise ValueError("Invalid emotion feature or training statistics")
    return ((x - mean) / scale).astype(np.float32)


def build(directory=DEFAULT_DIR, checkpoint=CHECKPOINT):
    directory, checkpoint = Path(directory), Path(checkpoint)
    directory.mkdir(parents=True, exist_ok=True)
    sha = file_hash(checkpoint)
    model, payload = load_model(checkpoint)
    validation = json.loads(checkpoint.with_name("validation.json").read_text(encoding="utf-8"))
    splits, provenance = verified_splits()
    if (sha != validation["checkpoint_sha256"] or payload["manifest_sha256"] != provenance
            or payload["normalization_fit_split"] != "train"):
        raise ValueError("Expected the verified, validation-selected speech classifier")
    report = {
        "checkpoint_sha256": sha, "manifest_sha256": provenance, "class_order": list(EMOTIONS),
        "embedding": "Three evenly sampled 3 s audio clips, mean post-GELU hidden vector, train-only z-score",
        "inference": "Offline, recording-level, no label or motion input",
        "normalization_fit_split": "train", "splits": {},
    }
    for split in SPLITS:
        match = alignment(split)
        # Annotations select the cohort and oracle targets only. The audio encoder
        # samples the WAV duration exactly as in encode_wav, even on held-out rows.
        rows = [dict(row, intervals=[(0, row["audio_seconds"])]) for row in splits[split]]
        vectors, labels, ids, sampled = extract_split(rows, split)
        if split != "test" and sampled != validation[f"{split}_sampled_audio_sha256"]:
            raise ValueError(f"Sampled {split} audio differs from the classifier training run")
        order = {name: i for i, name in enumerate(ids)}
        take = [order[name] for name in match["recordings"]]
        if not np.array_equal(labels[take], match["labels"]):
            raise ValueError("Labels do not match the speech pairs")
        raw = pooled_hidden(vectors[take], model, payload)
        if split == "train":
            mean = raw.mean(axis=0, dtype=np.float64).astype(np.float32)
            scale = raw.std(axis=0, dtype=np.float64).clip(min=1e-5).astype(np.float32)
        condition = standardize_hidden(raw, mean, scale)
        dest = directory / f"{split}.npz"
        temp = dest.with_suffix(".tmp.npz")
        np.savez(temp, **match, embedding=condition, raw_embedding=raw, mean=mean, scale=scale,
                 checkpoint=sha, class_order=EMOTIONS, sampled_audio=sampled, fps=FPS)
        temp.replace(dest)
        report["splits"][split] = {
            "recordings": len(ids), "frames": int((match["stops"] - match["starts"]).sum()),
            "class_counts": np.bincount(match["labels"], minlength=len(EMOTIONS)).tolist(),
            "sampled_audio_sha256": sampled, "sha256": file_hash(dest),
        }
        print(f"{split}: saved {len(ids)} recordings to {dest}", flush=True)
    report_json(directory / "report.json", report)


def encode_wav(wav_path, condition_dir=DEFAULT_DIR, checkpoint=CHECKPOINT):
    """Run the offline conditioning path on a WAV without labels, BVH, or an index."""
    with np.load(Path(condition_dir) / "train.npz") as train:
        if file_hash(Path(checkpoint)) != str(train["checkpoint"]):
            raise ValueError("Checkpoint differs from the conditioning cache")
        mean, scale = train["mean"], train["scale"]
    model, payload = load_model(Path(checkpoint))
    rate, samples = wavfile.read(wav_path)
    samples = as_float(samples)
    if not len(samples):
        raise ValueError("Expected at least one audio sample")
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        samples = resample_poly(samples, RATE // divisor, rate // divisor)
    if len(samples) < CLIP_SAMPLES:
        samples = np.pad(samples, (0, CLIP_SAMPLES - len(samples)))
    starts = clip_starts([(0, len(samples) / RATE)], len(samples))
    vectors = np.stack([features(samples[i:i + CLIP_SAMPLES]) for i in starts])
    return standardize_hidden(pooled_hidden(vectors, model, payload), mean, scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    build(args.directory, args.checkpoint)
