"""Train recording-level motion emotion probes on verified BEAT labels."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from limb_training.conditioned import load_baseline
from limb_training.conditioned_data import EMOTIONS, VerifiedMotionDataset
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.recording_features import MotionFeatures, summarize_motion
from limb_training.train_conditioned import class_scores, require_disjoint, save_checkpoint


PHASE = "canonical_recording_motion_v1"


def scripted_rows(dataset):
    rows = []
    for row in dataset.rows:
        match = re.fullmatch(r"([0-9]+)_[^_]+_([01])_([0-9]+)_([0-9]+)", Path(row["motion_path"]).stem)
        if not match or match[1] != row["speaker_id"]:
            raise ValueError(f"Unexpected BEAT recording name: {row['recording_id']}")
        if match[2] == "0":
            start, stop = int(match[3]), int(match[4])
            if start > stop:
                raise ValueError(f"Inverted prompt range: {row['recording_id']}")
            rows.append({**row, "prompt_start": start, "prompt_end": stop})
    return rows


def prompt_indices(train, validation):
    validation_ids = {i for row in validation for i in range(row["prompt_start"], row["prompt_end"] + 1)}
    keep = [i for i, row in enumerate(train)
            if validation_ids.isdisjoint(range(row["prompt_start"], row["prompt_end"] + 1))]
    if {train[i]["emotion_id"] for i in keep} != set(range(len(EMOTIONS))):
        raise ValueError("Removing validation prompts dropped a training class")
    return keep, sorted(validation_ids)


def read_windows(row, frames, clips, fps):
    count = min(row["cache_frames"], int(row["emotion_annotation_duration_seconds"] * fps))
    if count < frames + clips - 1:
        raise ValueError(f"Too little annotated motion to sample: {row['recording_id']}")
    starts = [(2 * i + 1) * (count - frames + 1) // (2 * clips) for i in range(clips)]
    folder = Path(row["cache_directory"])
    result = []
    for name in ("rotations_6d", "root_velocity"):
        source = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        try:
            windows = np.stack([source[start:start + frames] for start in starts])
        finally:
            del source
        if not np.isfinite(windows).all():
            raise ValueError(f"Nonfinite cache values: {row['recording_id']}")
        result.append(torch.from_numpy(windows))
    return result


def reconstruct_clips(model, motion, velocity, window):
    """Match the baseline's export stitching without motion derivative seams."""
    length = motion.shape[1]
    if length == window:
        return model(motion, velocity)
    weights = torch.hann_window(window + 2, periodic=False, device=motion.device)[1:-1].view(1, window, 1, 1)
    blend = torch.zeros_like(motion)
    totals = motion.new_zeros((1, length, 1, 1))
    for start in range(0, length - window + 1, window // 2):
        stop = start + window
        blend[:, start:stop] += model(motion[:, start:stop], velocity[:, start:stop]) * weights
        totals[:, start:stop] += weights
    return blend / totals


@torch.inference_mode()
def extract(rows, extractor, model, args, device, fps, tag, *, include_activity=False):
    groups = {name: {"temporal": [], "summary": []} for name in ("original", "reconstructed")}
    for index in range(0, len(rows), args.extract_batch):
        selected = rows[index:index + args.extract_batch]
        windows = [read_windows(row, args.frames, args.clips, fps) for row in selected]
        motion, velocities = (torch.cat(items).to(device) for items in zip(*windows))
        reconstructed = reconstruct_clips(model, motion, velocities, args.baseline_window)
        for name, pose in (("original", motion), ("reconstructed", reconstructed)):
            series = extractor(pose)
            # Four-frame averaging limits temporal aliasing while preserving fixed clip duration.
            reduced = F.avg_pool1d(series.transpose(1, 2), 4, 4).transpose(1, 2)
            summary = summarize_motion(series)
            groups[name]["temporal"].append(reduced.cpu().reshape(len(selected), args.clips, *reduced.shape[1:]))
            groups[name]["summary"].append(summary.cpu().reshape(len(selected), args.clips, -1))
            if include_activity:
                groups[name].setdefault("activity", []).append(
                    series.index_select(2, extractor.upper_body_speed_indices).mean((1, 2)).cpu().reshape(len(selected), args.clips))
        if index == 0 or (index + args.extract_batch) % 128 == 0 or index + len(selected) == len(rows):
            print(f"{tag} features {index + len(selected)}/{len(rows)} recordings", flush=True)
    return {key: {name: torch.cat(chunks) for name, chunks in values.items()} for key, values in groups.items()}


class RecordingProbe(nn.Module):
    def __init__(self, features, kind, mean, scale, classes=len(EMOTIONS)):
        super().__init__()
        self.kind = kind
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        if kind == "temporal":
            self.motion = nn.Sequential(nn.Conv1d(features, 64, 5, padding=2), nn.GroupNorm(8, 64), nn.SiLU(),
                                        nn.Conv1d(64, 64, 5, padding=4, dilation=2), nn.GroupNorm(8, 64), nn.SiLU(),
                                        nn.Conv1d(64, 64, 3, padding=4, dilation=4), nn.GroupNorm(8, 64), nn.SiLU())
            self.head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.20), nn.Linear(64, classes))
        else:
            self.head = nn.Sequential(nn.Dropout(0.30), nn.Linear(features, classes))

    def forward(self, values):
        batch, clips = values.shape[:2]
        values = ((values - self.mean) / self.scale).clamp(-8, 8)
        if self.kind == "temporal":
            values = self.motion(values.flatten(0, 1).transpose(1, 2))
            values = torch.cat((values.mean(2), values.amax(2)), dim=1).reshape(batch, clips, -1)
        return self.head(values).mean(1)


def labels(rows):
    return torch.tensor([row["emotion_id"] for row in rows], dtype=torch.long)


def metrics(predicted, truth):
    width = len(EMOTIONS)
    confusion = (truth * width + predicted).bincount(minlength=width ** 2).reshape(width, width)
    return class_scores(confusion)


@torch.inference_mode()
def score(model, groups, kind, rows, batch_size, device):
    model.eval()
    truth = labels(rows)
    result = {}
    for domain, group in groups.items():
        predictions = torch.cat([model(batch.to(device)).argmax(1).cpu() for batch in group[kind].split(batch_size)])
        result[domain] = metrics(predictions, truth)
        result[domain]["by_speaker"] = {}
        for speaker in sorted({row["speaker_id"] for row in rows}):
            mask = torch.tensor([row["speaker_id"] == speaker for row in rows])
            result[domain]["by_speaker"][speaker] = metrics(predictions[mask], truth[mask])
    return result


def fit(kind, groups, val_groups, train_rows, val_rows, args, device, output):
    torch.manual_seed(2026 + (kind == "summary"))
    original = groups["original"][kind]
    reconstructed = groups["reconstructed"][kind]
    dims = tuple(range(original.ndim - 1))
    mean = (original.mean(dims) + reconstructed.mean(dims)) / 2
    variance = ((original - mean).square().mean(dims) + (reconstructed - mean).square().mean(dims)) / 2
    model = RecordingProbe(original.shape[-1], kind, mean, variance.sqrt().clamp_min(1e-3)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    truth = labels(train_rows)
    weights = 1.0 / truth.bincount(minlength=len(EMOTIONS))[truth]
    best, history = -1.0, []
    checkpoint_path = output / f"{kind}_probe.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = torch.Generator().manual_seed(3500 + epoch)
        sampler = WeightedRandomSampler(weights, len(truth), generator=rng)
        loader = DataLoader(TensorDataset(original, reconstructed, truth), batch_size=args.batch_size, sampler=sampler)
        for raw, baseline, y in loader:
            view = torch.rand((len(y),) + (1,) * (raw.ndim - 1), generator=rng) >= 0.5
            values = torch.where(view, raw, baseline)
            # Randomly choose a subset of clips per recording each batch.
            selected = torch.randperm(args.clips, generator=rng)[:max(1, args.clips * 3 // 4)]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(values[:, selected].to(device)), y.to(device), label_smoothing=0.05)
            loss.backward()
            optimizer.step()
        validation = score(model, val_groups, kind, val_rows, args.batch_size, device)
        raw = validation["original"]["balanced_accuracy"]
        reconstructed_score = validation["reconstructed"]["balanced_accuracy"]
        selection = min(raw, reconstructed_score)
        history.append({"epoch": epoch, "original": raw, "reconstructed": reconstructed_score})
        if selection > best:
            best = selection
            save_checkpoint({"phase": PHASE, "kind": kind, "channels": original.shape[-1], "epoch": epoch,
                             "frames": args.frames, "clips": args.clips, "taxonomy": EMOTIONS,
                             "fps": args.fps, "baseline_sha256": args.baseline_sha256,
                             "label_sha256": args.label_sha256, "train_recordings": [row["recording_id"] for row in train_rows],
                             "state": model.state_dict()}, checkpoint_path)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"{output.name}/{kind} epoch {epoch}/{args.epochs} raw={raw:.3f} rebuilt={reconstructed_score:.3f} best={best:.3f}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state"])
    return {"best_epoch": checkpoint["epoch"], "history": history,
            "validation": score(model, val_groups, kind, val_rows, args.batch_size, device)}


def subset(groups, indices):
    return {domain: {kind: tensor[indices] for kind, tensor in values.items()} for domain, values in groups.items()}


def recording_vectors(groups, device):
    # Aggregate across the fixed clip sample so gesture variation over a take enters the audit.
    return {domain: torch.cat((kind["summary"].mean(1), kind["summary"].std(1, unbiased=False)), dim=1).to(device)
            for domain, kind in groups.items()}


def kernel(distances, bandwidth):
    return torch.exp(-distances / (2 * bandwidth ** 2))


@torch.no_grad()
def audit_fit_model(vectors, truth, bandwidth, ridge):
    features = torch.cat(tuple(vectors.values()))
    targets = truth.repeat(len(vectors))
    mean = features.mean(0)
    scale = features.std(0, unbiased=False).clamp_min(1e-3)
    features = ((features - mean) / scale).clamp(-6, 6) / features.shape[-1] ** 0.5
    gram = kernel(torch.cdist(features, features).square(), bandwidth)
    class_weight = len(targets) / (len(EMOTIONS) * targets.bincount(minlength=len(EMOTIONS)))
    gram.diagonal().add_(ridge / class_weight[targets])
    coefficients = torch.linalg.solve(gram, F.one_hot(targets, len(EMOTIONS)).float())
    return {"references": features, "mean": mean, "scale": scale, "coefficients": coefficients, "bandwidth": bandwidth}


def audit_predict(model, values):
    features = ((values - model["mean"]) / model["scale"]).clamp(-6, 6) / values.shape[-1] ** 0.5
    distances = torch.cdist(features, model["references"]).square()
    return (kernel(distances, model["bandwidth"]) @ model["coefficients"]).argmax(1).cpu()


def audit_score(model, vectors, rows):
    truth = labels(rows)
    result = {}
    for domain, features in vectors.items():
        predicted = audit_predict(model, features)
        result[domain] = metrics(predicted, truth)
        result[domain]["by_speaker"] = {}
        for speaker in sorted({row["speaker_id"] for row in rows}):
            mask = torch.tensor([row["speaker_id"] == speaker for row in rows])
            result[domain]["by_speaker"][speaker] = metrics(predicted[mask], truth[mask])
    return result


def select_audit(train, val, train_rows, val_rows, args, device, output):
    training = recording_vectors(train, device)
    validation = recording_vectors(val, device)
    ids = [row["speaker_id"] for row in train_rows]
    speakers = sorted(set(ids), key=int)
    folds = [{*speakers[num::3]} for num in range(3)]
    trials = []
    for bandwidth in (0.5, 1.0, 2.0):
        for ridge in (0.05, 0.25, 1.0):
            fold_scores = []
            for held in folds:
                fit_mask = torch.tensor([i not in held for i in ids], device=device)
                inner = {domain: vectors[fit_mask] for domain, vectors in training.items()}
                held_vectors = {domain: vectors[~fit_mask] for domain, vectors in training.items()}
                fit_rows = [row for row in train_rows if row["speaker_id"] not in held]
                held_rows = [row for row in train_rows if row["speaker_id"] in held]
                if set(labels(fit_rows).tolist()) != set(range(len(EMOTIONS))):
                    raise ValueError("Training fold has a missing emotion")
                model = audit_fit_model(inner, labels(fit_rows).to(device), bandwidth, ridge)
                scores = audit_score(model, held_vectors, held_rows)
                fold_scores.append(min(item["balanced_accuracy"] for item in scores.values()))
            trials.append({"bandwidth": bandwidth, "ridge": ridge, "fold_scores": fold_scores})
    chosen = max(trials, key=lambda trial: sum(trial["fold_scores"]))
    model = audit_fit_model(training, labels(train_rows).to(device), chosen["bandwidth"], chosen["ridge"])
    payload = {"phase": PHASE, "kind": "kernel_audit", "model": model, "fps": args.fps, "frames": args.frames,
               "clips": args.clips, "taxonomy": EMOTIONS, "baseline_sha256": args.baseline_sha256,
               "label_sha256": args.label_sha256, "train_recordings": [row["recording_id"] for row in train_rows]}
    save_checkpoint(payload, output / "kernel_audit.pt")
    scores = audit_score(model, validation, val_rows)
    print(f"kernel audit raw={scores['original']['balanced_accuracy']:.3f} "
          f"rebuilt={scores['reconstructed']['balanced_accuracy']:.3f}", flush=True)
    return {"chosen": chosen, "trials": trials, "fold_speakers": [sorted(held, key=int) for held in folds],
            "selection": "three speaker-disjoint folds within training only", "validation": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/limb_reconstruction/last.pt"))
    parser.add_argument("--labels", type=Path, default=Path("manifests/emotion_audit"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--clips", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--extract-batch", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--kernel-audit-only", action="store_true", help="Run an independent prompt-disjoint recording classifier")
    args = parser.parse_args()
    if min(args.frames, args.clips, args.epochs, args.batch_size, args.extract_batch) < 1:
        parser.error("Clip and training counts must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if any(args.run_dir.iterdir()):
        parser.error("Use an empty output directory for a new run")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    base, frozen = load_baseline(args.baseline, device)
    motion = frozen["config"]["motion"]
    args.fps = motion["target_fps"]
    window = motion["window_frames"]
    if args.frames % window != 0 or args.frames % 4 != 0:
        parser.error("Clip length must be a multiple of the frozen reconstruction window and four")
    args.baseline_window = window
    skeleton = json.loads((PROJECT_ROOT / frozen["config"]["skeleton"]).read_text(encoding="utf-8"))
    extractor = MotionFeatures(skeleton, args.fps).to(device)
    train, validation = (VerifiedMotionDataset(frozen["cache_root"], split, args.labels, args.frames, args.frames)
                         for split in ("beat_train", "beat_validation"))
    require_disjoint(train, validation)
    train_rows, val_rows = scripted_rows(train), scripted_rows(validation)
    prompt_disjoint, validation_prompts = prompt_indices(train_rows, val_rows)
    args.baseline_sha256 = file_hash(args.baseline)
    args.label_sha256 = {"train": train.label_index_sha256, "validation": validation.label_index_sha256}
    print(f"{len(train_rows)} scripted train recordings; {len(prompt_disjoint)} with validation prompts removed; "
          f"{len(val_rows)} held-out validation recordings", flush=True)
    val_groups = extract(val_rows, extractor, base, args, device, args.fps, "validation")
    if args.kernel_audit_only:
        train_rows = [train_rows[i] for i in prompt_disjoint]
    train_groups = extract(train_rows, extractor, base, args, device, args.fps, "train")
    report = {"phase": PHASE, "device": str(device), "frames": args.frames, "clips": args.clips, "fps": args.fps,
              "baseline_sha256": args.baseline_sha256, "label_sha256": args.label_sha256,
              "validation_recordings": len(val_rows), "validation_prompts": validation_prompts, "runs": {},
              "selection": "validation only; maximize minimum original/reconstructed balanced accuracy",
              "chance_balanced_accuracy": 1 / len(EMOTIONS), "test_evaluated": False}
    if args.kernel_audit_only:
        report["selection"] = "three speaker-disjoint folds within training only"
        report["training_recordings"] = len(train_rows)
        report["kernel_audit"] = select_audit(train_groups, val_groups, train_rows, val_rows, args, device, args.run_dir)
        (args.run_dir / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return
    for name, indices in (("speaker_disjoint", list(range(len(train_rows)))), ("speaker_and_prompt_disjoint", prompt_disjoint)):
        output = args.run_dir / name
        output.mkdir()
        rows = [train_rows[i] for i in indices]
        train_selection = subset(train_groups, indices)
        report["runs"][name] = {"recordings_by_class": dict(Counter(row["emotion"] for row in rows)),
                                 "probes": {kind: fit(kind, train_selection, val_groups, rows, val_rows, args, device, output)
                                            for kind in ("temporal", "summary")}}
        (args.run_dir / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Completed validation: {args.run_dir / 'validation_report.json'}", flush=True)


if __name__ == "__main__":
    main()
