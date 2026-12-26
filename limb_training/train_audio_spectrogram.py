"""Compare speech probes on BEAT validation speakers and unseen prompt IDs."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile
import torch
from torch import nn
from torch.nn import functional as F

from limb_training.config import file_hash
from limb_training.train_audio_condition import (
    CLIP_SAMPLES, EMOTIONS, MEL_BANK, RATE, WINDOW, as_float, clip_starts,
    features, metrics, model_for, report_json, verified_splits,
)


def scripted_prompts(row):
    match = re.fullmatch(r"[0-9]+_[^_]+_([01])_([0-9]+)_([0-9]+)", row["variant_id"])
    if match is None:
        raise ValueError(f"Unexpected BEAT recording name: {row['recording_id']}")
    if match[1] != "0":
        return set()
    first, last = int(match[2]), int(match[3])
    if not 0 <= first <= last <= 118:
        raise ValueError(f"Invalid scripted prompt span: {row['recording_id']}")
    return set(range(first, last + 1))


def prompt_disjoint(splits):
    validation = [(row, scripted_prompts(row)) for row in splits["validation"]]
    validation_ids = set().union(*(prompts for _, prompts in validation))
    if any(not prompts for _, prompts in validation):
        raise ValueError("Expected an entirely scripted validation split")
    train = []
    for row in splits["train"]:
        prompts = scripted_prompts(row)
        if prompts and not prompts & validation_ids:
            train.append(row)
    return train, [row for row, _ in validation], validation_ids


def log_mel(samples):
    frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::320]
    tapered = (frames - frames.mean(axis=1, keepdims=True)) * WINDOW
    power = np.abs(rfft(tapered, n=512, axis=1, workers=1)) ** 2
    mel = np.einsum("tf,fm->mt", power, MEL_BANK, optimize=False)
    return np.log(np.maximum(mel, 1e-8)).astype(np.float32)


def read_recordings(rows, name):
    sequences, summaries, targets = [], [], []
    digest = hashlib.sha256()
    for i, row in enumerate(rows, 1):
        rate, samples = wavfile.read(row["audio_path"], mmap=True)
        if (rate != RATE or rate != row["audio_sample_rate"] or samples.ndim != 1
                or row["audio_channels"] != 1 or abs(len(samples) / rate - row["audio_seconds"]) > 1 / RATE):
            raise ValueError(f"Audio disagrees with the verified manifest: {row['recording_id']}")
        starts = clip_starts(row["intervals"], len(samples))
        digest.update(f"{row['recording_id']}:{starts}\n".encode())
        clips = [as_float(samples[start:start + CLIP_SAMPLES]) for start in starts]
        for clip in clips:
            digest.update(clip.astype("<f4", copy=False).tobytes())
        sequences.append([log_mel(clip) for clip in clips])
        summaries.append([features(clip) for clip in clips])
        targets.append(row["emotion_id"])
        if i % 100 == 0 or i == len(rows):
            print(f"{name}: decoded {i}/{len(rows)} recordings", flush=True)
    return torch.tensor(np.asarray(sequences)), torch.tensor(np.asarray(summaries)), torch.tensor(targets), digest.hexdigest()


class TemporalAudioProbe(nn.Module):
    def __init__(self, bands):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(bands, 32, 7, stride=2, padding=3), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 32, 7, stride=2, padding=3), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 48, 5, padding=2), nn.GroupNorm(4, 48), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(96, 48), nn.GELU(), nn.Dropout(0.25), nn.Linear(48, len(EMOTIONS)))

    def forward(self, samples):
        hidden = self.temporal(samples)
        pooled = torch.cat((hidden.mean(-1), (hidden.var(-1, correction=0) + 1e-5).sqrt()), dim=-1)
        return self.head(pooled)


def recording_logits(model, values):
    batch, clips = values.shape[:2]
    return model(values.flatten(0, 1)).reshape(batch, clips, len(EMOTIONS)).mean(1)


def fit_probe(name, model, train, labels, validation, truth, epochs, class_weight_power):
    axes = (0, 1, 3) if train.ndim == 4 else (0, 1)
    mean = train.mean(axes, keepdim=True)
    scale = train.std(axes, correction=0, keepdim=True).clamp_min(1e-5)
    train = ((train - mean) / scale).clamp(-8, 8)
    validation = ((validation - mean) / scale).clamp(-8, 8)
    counts = torch.bincount(labels, minlength=len(EMOTIONS))
    if (counts == 0).any():
        raise ValueError("Prompt-disjoint training lost an emotion class")
    weights = (counts.sum() / counts.float()).pow(class_weight_power)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.005)
    history, best_key = [], (-1, -1)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(train)).split(32):
            samples = train[batch]
            if train.ndim == 4:
                # Shared gain per example and occasional mel bands suppressed.
                samples = samples + torch.randn(len(samples), 1, 1, 1) * 0.15
                mask = torch.rand(len(samples), 1, samples.shape[2], 1) < 0.07
                samples = samples.masked_fill(mask, 0)
            logits = recording_logits(model, samples)
            loss = F.cross_entropy(logits, labels[batch], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.inference_mode():
            prediction = torch.cat([recording_logits(model, batch).argmax(dim=1) for batch in validation.split(32)])
        result = metrics(truth.numpy(), prediction.numpy())
        key = (result["macro_f1"], result["balanced_accuracy"])
        step = {"epoch": epoch + 1, "loss": total / len(train), "macro_f1": key[0], "balanced_accuracy": key[1]}
        history.append(step)
        if key > best_key:
            best_key = key
            best = {"epoch": epoch + 1, "metrics": result,
                    "state": {key: value.detach().clone() for key, value in model.state_dict().items()},
                    "mean": mean, "scale": scale, "validation_predictions": prediction.tolist()}
        print(f"{name} epoch {epoch + 1}/{epochs}: macro F1={key[0]:.4f}, balanced accuracy={key[1]:.4f}", flush=True)
        if epoch + 1 - best["epoch"] >= 10:
            break
    return best, history


def run(directory, epochs, seed, class_weight_power):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Use an empty output directory")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    splits, provenance = verified_splits()
    train, validation, prompt_ids = prompt_disjoint(splits)
    print(f"Prompt-disjoint split: {len(train)} train, {len(validation)} validation on {len(prompt_ids)} prompt IDs", flush=True)
    train_sequences, train_summaries, labels, train_digest = read_recordings(train, "train")
    validation_sequences, validation_summaries, truth, validation_digest = read_recordings(validation, "validation")
    report = {"protocol": "scripted BEAT training speakers and validation prompt ranges are disjoint",
              "seed": seed, "class_weight_power": class_weight_power,
              "selection": "validation macro F1, then balanced accuracy, then earliest epoch",
              "manifest_sha256": provenance,
              "train_sampled_audio_sha256": train_digest, "validation_sampled_audio_sha256": validation_digest,
              "train_recording_ids": [row["recording_id"] for row in train],
              "validation_recording_ids": [row["recording_id"] for row in validation],
              "training_class_counts": dict(Counter(row["emotion"] for row in train)),
              "validation_speakers": sorted({row["speaker_id"] for row in validation}),
              "validation_prompt_ids": sorted(prompt_ids), "validation_only": True,
              "neutral_majority": metrics(truth.numpy(), np.zeros_like(truth.numpy())), "models": {}}
    for name, training, held in (("summary", train_summaries, validation_summaries),
                                ("temporal_log_mel", train_sequences, validation_sequences)):
        torch.manual_seed(seed)
        model = model_for(training.shape[-1]) if name == "summary" else TemporalAudioProbe(training.shape[-2])
        best, history = fit_probe(name, model, training, labels, held, truth, epochs, class_weight_power)
        output = directory / f"{name}.pt"
        temporary = output.with_suffix(".tmp")
        torch.save({"format_version": 1, "architecture": name, "class_order": EMOTIONS, "epoch": best["epoch"],
                    "model_state": best["state"], "normalization_mean": best["mean"],
                    "normalization_scale": best["scale"], "sample_rate": RATE, "clip_samples": CLIP_SAMPLES,
                    "validation_prompt_ids": sorted(prompt_ids), "train_sampled_audio_sha256": train_digest,
                    "manifest_sha256": provenance}, temporary)
        temporary.replace(output)
        report["models"][name] = {"checkpoint_sha256": file_hash(output), "selected_epoch": best["epoch"],
                                  "validation": best["metrics"], "history": history,
                                  "validation_predictions": best["validation_predictions"]}
        report_json(directory / "validation.json", report)
    print(f"Saved validation report: {directory / 'validation.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--class-weight-power", type=float, default=1.0)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not 0 <= args.class_weight_power <= 1:
        parser.error("--class-weight-power must be between 0 and 1")
    run(args.run_dir, args.epochs, args.seed, args.class_weight_power)


if __name__ == "__main__":
    main()
