"""Fit and evaluate a CPU speech emotion predictor using the verified BEAT split."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import scipy
from scipy.fft import dct, irfft, rfft
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch
from torch import nn

from limb_training.config import PROJECT_ROOT, file_hash, read_jsonl


EMOTIONS = ("neutral", "happiness", "anger", "sadness", "contempt", "surprise", "fear", "disgust")
AUDIT_ROOT = PROJECT_ROOT / "manifests/emotion_audit"
SPLIT_REPORT = PROJECT_ROOT / "manifests/splits/split_report.json"
PINNED_HASHES = {
    AUDIT_ROOT / "annotation_report.json": "8bf3405cfdc72e1962eaf77c60fceebbc557b2f25bb4e36a4bca51f03c154593",
    AUDIT_ROOT / "verified_segments.jsonl": "8c8767f0436004c78cf7d3e0c82ca20c66ed2396969bed8792d8fa2da40a4c78",
    SPLIT_REPORT: "eca813da5ec1c297e5ee7bfb35dbd02bcedd406e07d9c3591801b85d71b8dfc0",
}
RATE = 16000
CLIP_SAMPLES = 3 * RATE
CLIPS_PER_RECORDING = 3
FEATURE_RECIPE = "mfcc20-deltas-logmel32-autocorrelation-prosody-v1"
MODEL_NAME = "audio_condition.pt"


def verified_splits():
    provenance = {}
    for path, expected in PINNED_HASHES.items():
        if file_hash(path) != expected:
            raise ValueError(f"Pinned BEAT provenance changed: {path}")
        provenance[str(path.relative_to(PROJECT_ROOT))] = expected
    report = json.loads((AUDIT_ROOT / "annotation_report.json").read_text(encoding="utf-8"))
    declared_splits = json.loads(SPLIT_REPORT.read_text(encoding="utf-8"))
    if tuple(report["taxonomy"][str(i)] for i in range(len(EMOTIONS))) != EMOTIONS:
        raise ValueError("BEAT emotion IDs differ from the model output columns")
    intervals = defaultdict(list)
    for segment in read_jsonl(AUDIT_ROOT / "verified_segments.jsonl"):
        intervals[segment["recording_id"]].append(segment)
    splits, seen_recordings, seen_speakers, seen_audio = {}, set(), set(), set()
    for split in ("train", "validation", "test"):
        name = f"beat_{split}"
        manifest = AUDIT_ROOT / "emotion_ready" / f"{name}.jsonl"
        coverage = report["cache_coverage"][name]
        digest = file_hash(manifest)
        if digest != coverage["annotated_index_sha256"]:
            raise ValueError(f"Verified index hash differs from the audit: {manifest}")
        provenance[str(manifest.relative_to(PROJECT_ROOT))] = digest
        rows = sorted(read_jsonl(manifest), key=lambda row: row["recording_id"])
        speakers = {row["speaker_id"] for row in rows}
        expected_held = set(declared_splits["validation_speakers"] + declared_splits["test_speakers"])
        if split == "train" and speakers & expected_held:
            raise ValueError("Train contains a held-out speaker")
        if split != "train" and speakers != set(declared_splits[f"{split}_speakers"]):
            raise ValueError(f"Unexpected speaker set for {split}")
        if speakers & seen_speakers or len(rows) != coverage["verified_recordings"]:
            raise ValueError(f"Split audit mismatch for {split}")
        seen_speakers.update(speakers)
        for row in rows:
            recording = row["recording_id"]
            audio_key = os.path.normcase(os.path.abspath(row["audio_path"]))
            label_id = row["emotion_id"]
            if (
                row["dataset"] != "BEAT" or row["mirrored"] or recording in seen_recordings
                or audio_key in seen_audio or recording.split("/", 1)[0] != row["speaker_id"]
                or row["emotion_annotation_status"] != "official_csv_and_documented_filename_agree"
                or type(label_id) is not int or not 0 <= label_id < len(EMOTIONS)
                or row["emotion"] != EMOTIONS[label_id]
            ):
                raise ValueError(f"Duplicate or unverified recording: {recording}")
            seen_recordings.add(recording)
            seen_audio.add(audio_key)
            verified = intervals[recording]
            if not verified or any(
                s["dataset"] != "BEAT" or s["emotion_id"] != label_id
                or s["source_sha256"] != row["emotion_annotation_sha256"]
                or s["source_url"] != row["emotion_label_source"]
                for s in verified
            ):
                raise ValueError(f"Annotation interval mismatch: {recording}")
            row["intervals"] = [(s["start_seconds"], s["end_seconds"]) for s in verified]
        if dict(Counter(row["emotion"] for row in rows)) != coverage["recordings_by_emotion"]:
            raise ValueError(f"Emotion counts do not match the audit: {split}")
        splits[split] = rows
    return splits, provenance


def clip_starts(intervals, sample_count):
    """Select three starting points spanning all fully covered annotation intervals."""
    ranges = []
    for start, end in sorted(intervals):
        first = max(0, math.ceil(start * RATE))
        last = min(sample_count, math.floor(end * RATE)) - CLIP_SAMPLES
        if first <= last:
            ranges.append((first, last + 1))
    if not ranges:
        raise ValueError("No fully covered 3-second audio clip")
    count = sum(stop - start for start, stop in ranges)
    starts = []
    for i in range(CLIPS_PER_RECORDING):
        offset = ((2 * i + 1) * count) // (2 * CLIPS_PER_RECORDING)
        for start, stop in ranges:
            length = stop - start
            if offset < length:
                starts.append(start + offset)
                break
            offset -= length
    return starts


def as_float(samples):
    if samples.dtype.kind == "i":
        samples = samples.astype(np.float32) / abs(np.iinfo(samples.dtype).min)
    elif samples.dtype.kind == "u":
        midpoint = (np.iinfo(samples.dtype).max + 1) / 2
        samples = (samples.astype(np.float32) - midpoint) / midpoint
    elif samples.dtype.kind == "f":
        samples = samples.astype(np.float32)
    else:
        raise ValueError(f"Unsupported WAV sample type: {samples.dtype}")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("Expected finite mono audio after decoding")
    return samples


def mel_bank():
    frequencies = np.fft.rfftfreq(512, 1 / RATE)
    bounds = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 7800 / 700), 34) / 2595) - 1)
    rising = (frequencies[:, None] - bounds[:-2]) / np.diff(bounds)[:-1]
    falling = (bounds[2:] - frequencies[:, None]) / np.diff(bounds)[1:]
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


MEL_BANK = mel_bank()
WINDOW = np.hanning(400).astype(np.float32)


def features(samples):
    frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160]
    tapered = (frames - frames.mean(axis=1, keepdims=True)) * WINDOW
    spectrum = np.abs(rfft(tapered, n=512, axis=1, workers=1)) ** 2
    log_mel = np.log(np.maximum(1e-8, np.einsum("ij,jk->ik", spectrum, MEL_BANK, optimize=False)))
    mfcc = dct(log_mel, type=2, norm="ortho", axis=1)[:, :20]
    deltas = np.diff(mfcc, axis=0)
    energy = np.log(np.maximum(1e-8, np.mean(frames ** 2, axis=1)))
    zero_crossings = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)

    autocorr = irfft(np.abs(rfft(tapered[::2], n=1024, axis=1, workers=1)) ** 2, axis=1, workers=1)
    low_lag, high_lag = RATE // 450, RATE // 65
    band = autocorr[:, low_lag:high_lag + 1] / np.maximum(autocorr[:, :1], 1e-8)
    peaks = np.argmax(band, axis=1)
    strength = np.max(band, axis=1)
    voiced = (strength >= 0.28) & (energy[::2] >= -11.5)
    pitch = np.log(RATE / (low_lag + peaks[voiced]))
    pitch_quantiles = np.percentile(pitch, [10, 25, 50, 75, 90]) if len(pitch) else np.zeros(5)
    return np.concatenate([
        mfcc.mean(axis=0), mfcc.std(axis=0), np.percentile(mfcc, 10, axis=0),
        np.percentile(mfcc, 90, axis=0), deltas.std(axis=0), log_mel.mean(axis=0),
        log_mel.std(axis=0), np.percentile(energy, [5, 25, 50, 75, 95]),
        [energy.std(), zero_crossings.mean(), zero_crossings.std(), voiced.mean(), strength.mean()],
        pitch_quantiles,
    ]).astype(np.float32)


def extract_split(rows, split):
    vectors, labels, recording_ids = [], [], []
    audio_digest = hashlib.sha256()
    for index, row in enumerate(rows, 1):
        rate, samples = wavfile.read(row["audio_path"], mmap=True)
        if (
            rate != RATE or row["audio_sample_rate"] != rate or row["audio_channels"] != 1
            or samples.ndim != 1 or abs(len(samples) / rate - row["audio_seconds"]) > 1 / RATE
        ):
            raise ValueError(f"Audio decoding disagrees with the verified manifest: {row['recording_id']}")
        starts = clip_starts(row["intervals"], len(samples))
        audio_digest.update(f"{row['recording_id']}:{starts}\n".encode())
        clips = [as_float(samples[start:start + CLIP_SAMPLES]) for start in starts]
        for clip in clips:
            audio_digest.update(clip.astype("<f4", copy=False).tobytes())
        vectors.append([features(clip) for clip in clips])
        labels.append(row["emotion_id"])
        recording_ids.append(row["recording_id"])
        if index % 200 == 0 or index == len(rows):
            print(f"{split}: decoded {index}/{len(rows)} verified recordings", flush=True)
    return np.array(vectors), np.array(labels, dtype=np.int64), recording_ids, audio_digest.hexdigest()


def model_for(dimension):
    return nn.Sequential(nn.Linear(dimension, 128), nn.GELU(), nn.Dropout(0.2),
                         nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, len(EMOTIONS)))


def metrics(actual, predicted):
    confusion = np.zeros((len(EMOTIONS), len(EMOTIONS)), dtype=np.int64)
    np.add.at(confusion, (actual, predicted), 1)
    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    correct = confusion.diagonal()
    recall = correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(support + predicted_count, 1)
    return {
        "recordings": len(actual), "accuracy": float(correct.sum() / len(actual)),
        "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean()),
        "class_order": list(EMOTIONS), "confusion_actual_by_predicted": confusion.tolist(),
        "per_class": {name: {"support": int(support[i]), "recall": float(recall[i]), "f1": float(f1[i])}
                      for i, name in enumerate(EMOTIONS)},
    }


@torch.inference_mode()
def probabilities(model, vectors, mean, scale):
    model.eval()
    values = ((torch.as_tensor(vectors) - mean) / scale).clamp(-8, 8)
    return model(values).softmax(-1).mean(-2).numpy()


def report_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def fit(run_dir, epochs, seed):
    checkpoint = run_dir / MODEL_NAME
    if checkpoint.exists():
        raise FileExistsError(f"Use a fresh run directory: {checkpoint}")
    splits, provenance = verified_splits()
    train, target, _, train_digest = extract_split(splits["train"], "train")
    validation, val_target, _, val_digest = extract_split(splits["validation"], "validation")
    torch.manual_seed(seed)
    flat_train = torch.from_numpy(train.reshape(-1, train.shape[-1]))
    mean = flat_train.mean(0)
    scale = flat_train.std(0, correction=0).clamp_min(1e-5)
    standardized = ((flat_train - mean) / scale).clamp(-8, 8)
    clip_labels = torch.from_numpy(np.repeat(target, CLIPS_PER_RECORDING))
    counts = torch.bincount(clip_labels, minlength=len(EMOTIONS))
    if (counts == 0).any():
        raise ValueError("Every emotion must have verified training examples")
    weights = counts.sum() / (counts.float() * len(EMOTIONS))
    model = model_for(train.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.005)
    best_key, best_epoch, best_state, best_metrics = (-1.0, -1.0), 0, None, None
    validation_baseline = metrics(val_target, np.full_like(val_target, int(np.bincount(target).argmax())))
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        average = []
        for batch in torch.randperm(len(standardized)).split(128):
            logits = model(standardized[batch])
            loss = nn.functional.cross_entropy(logits, clip_labels[batch], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            average.append(loss.item())
        measured = metrics(val_target, probabilities(model, validation, mean, scale).argmax(-1))
        key = measured["macro_f1"], measured["balanced_accuracy"]
        if key > best_key:
            best_key, best_epoch = key, epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            best_metrics = measured
        history.append({"epoch": epoch, "train_loss": float(np.mean(average)), "validation_macro_f1": key[0],
                        "validation_balanced_accuracy": key[1]})
        print(f"Epoch {epoch}/{epochs}: loss={np.mean(average):.4f}, validation macro F1={key[0]:.4f}", flush=True)
        if epoch - best_epoch >= 12:
            break
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1, "class_order": list(EMOTIONS), "feature_recipe": FEATURE_RECIPE,
        "sample_rate": RATE, "clip_samples": CLIP_SAMPLES, "clips_per_recording": CLIPS_PER_RECORDING,
        "feature_count": train.shape[-1], "model_state": best_state, "mean": mean, "scale": scale,
        "normalization_fit_split": "train", "manifest_sha256": provenance, "selected_epoch": best_epoch,
        "training_majority_id": int(np.bincount(target).argmax()),
    }
    checkpoint_temp = checkpoint.with_suffix(".pt.tmp")
    torch.save(payload, checkpoint_temp)
    checkpoint_temp.replace(checkpoint)
    report_json(run_dir / "validation.json", {
        "checkpoint_sha256": file_hash(checkpoint), "selected_epoch": best_epoch,
        "selection": "validation macro F1, then balanced accuracy, then earliest epoch",
        "validation": best_metrics, "validation_majority_baseline": validation_baseline, "history": history,
        "feature_recipe": FEATURE_RECIPE, "clips_per_recording": CLIPS_PER_RECORDING, "clip_seconds": 3,
        "seed": seed, "packages": {"numpy": str(np.__version__), "scipy": str(scipy.__version__),
                                     "torch": str(torch.__version__)},
        "manifest_sha256": provenance, "training_speakers": sorted({r["speaker_id"] for r in splits["train"]}),
        "train_class_counts": dict(zip(EMOTIONS, np.bincount(target).tolist())),
        "train_sampled_audio_sha256": train_digest, "validation_sampled_audio_sha256": val_digest,
    })
    print(f"Selected epoch {best_epoch}: validation macro F1={best_key[0]:.4f}. Saved {checkpoint}")


def load_model(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        payload["format_version"] != 1 or payload["feature_recipe"] != FEATURE_RECIPE
        or payload["sample_rate"] != RATE or payload["clip_samples"] != CLIP_SAMPLES
        or payload["clips_per_recording"] != CLIPS_PER_RECORDING or tuple(payload["class_order"]) != EMOTIONS
    ):
        raise ValueError("Audio model configuration differs from this feature extractor")
    model = model_for(payload["feature_count"])
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def test(run_dir):
    checkpoint = run_dir / MODEL_NAME
    validation = json.loads((run_dir / "validation.json").read_text(encoding="utf-8"))
    checkpoint_digest = file_hash(checkpoint)
    if checkpoint_digest != validation["checkpoint_sha256"]:
        raise ValueError("The checkpoint differs from the model selected on validation")
    model, payload = load_model(checkpoint)
    splits, provenance = verified_splits()
    if provenance != payload["manifest_sha256"]:
        raise ValueError("The verified manifests differ from those used during selection")
    vectors, labels, recordings, sampled_digest = extract_split(splits["test"], "test")
    estimates = probabilities(model, vectors, payload["mean"], payload["scale"])
    output = metrics(labels, estimates.argmax(-1))
    report_json(run_dir / "test.json", {
        "checkpoint_sha256": checkpoint_digest, "sampled_audio_sha256": sampled_digest,
        "test": output, "test_majority_baseline": metrics(labels, np.full_like(labels, payload["training_majority_id"])),
        "predictions": [{"recording_id": name, "emotion_id": int(label), "probabilities": pred.tolist()}
                        for name, label, pred in zip(recordings, labels, estimates)],
    })
    print(f"Frozen test: {output['recordings']} recordings, macro F1={output['macro_f1']:.4f}, "
          f"balanced accuracy={output['balanced_accuracy']:.4f}")


def predict_wav(checkpoint, wav_path, start_seconds=None):
    model, payload = load_model(checkpoint)
    rate, samples = wavfile.read(wav_path)
    samples = as_float(samples)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        samples = resample_poly(samples, RATE // divisor, rate // divisor)
    if start_seconds is None:
        starts = clip_starts([(0, len(samples) / RATE)], len(samples))
    else:
        start = round(start_seconds * RATE)
        if start < 0 or start + CLIP_SAMPLES > len(samples):
            raise ValueError("Requested 3-second clip extends beyond this WAV")
        starts = [start]
    vectors = np.stack([features(samples[start:start + CLIP_SAMPLES]) for start in starts])
    scores = probabilities(model, vectors, payload["mean"], payload["scale"])
    index = int(scores.argmax())
    return {"emotion_id": index, "emotion": EMOTIONS[index], "class_order": list(EMOTIONS),
            "probabilities": scores.tolist(), "clip_starts_seconds": [start / RATE for start in starts]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit", help="Fit on train and select using validation")
    train.add_argument("--run-dir", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--seed", type=int, default=2026)
    evaluate = sub.add_parser("test", help="Evaluate the frozen selected checkpoint once")
    evaluate.add_argument("--run-dir", type=Path, required=True)
    predict = sub.add_parser("predict", help="Infer from a WAV using the frozen checkpoint")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--wav", type=Path, required=True)
    predict.add_argument("--start-seconds", type=float)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "fit":
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        fit(args.run_dir, args.epochs, args.seed)
    elif args.command == "test":
        test(args.run_dir)
    else:
        print(json.dumps(predict_wav(args.checkpoint, args.wav, args.start_seconds), indent=2))


if __name__ == "__main__":
    main()
