"""Independent sequence-based validation of neutral-reference motion conditioning."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json

import torch
from torch import nn
from torch.nn import functional as F

from limb_training.conditioned import load_baseline
from limb_training.conditioned_data import VerifiedMotionDataset
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.recording_features import CHAINS, DIRECTION_PAIRS, LOWER_BODY, MotionFeatures, UPPER_BODY
from limb_training.train_conditioned import require_disjoint, save_checkpoint
from limb_training.train_paired_sadness_probe import (
    TRAIN_REFERENCE_PROMPTS, VALIDATION_REFERENCE_PROMPTS, group_key, inner_folds, reserve_references,
)
from limb_training.train_recording_probe import extract, prompt_indices, scripted_rows
from limb_training.train_three_class import PROBE_GATE, TAXONOMY, metrics, passes, pilot_rows, write_report


EXPERIMENT = "paired_temporal_kernel_v1"
FEATURE_MODES = ("temporal", "temporal_and_posture")
BANDWIDTHS = (0.5, 1.0, 2.0)
RIDGES = (0.03, 0.20, 1.0)


def pool_series(series):
    """Use the same 60-to-15 FPS feature averaging as the recording probes."""
    if series.ndim != 4 or series.shape[-2] % 4 or series.shape[-2] < 64:
        raise ValueError("Expected [batch, clips, raw frames, motion channels] with at least 64 frames")
    return series.reshape(*series.shape[:2], -1, 4, series.shape[-1]).mean(-2)


def signals(series):
    names = UPPER_BODY + LOWER_BODY
    points, directions, chains = len(names), 3 * len(DIRECTION_PAIRS), len(CHAINS)
    position, direction, bend, reach, spread, speed, acceleration = series.split(
        (3 * points, directions, chains, chains, 1, points, points), dim=-1)
    position = position.reshape(*position.shape[:-1], points, 3)
    important = [names.index(name) for name in ("Spine3", "Head", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")]
    pose = torch.cat((position[..., important, 1:].flatten(-2), direction[..., :6],
                      bend[..., [0, 2]], reach[..., [0, 2]], spread), dim=-1)
    dynamic = torch.cat((torch.log1p(speed[..., important]), torch.log1p(acceleration[..., important])), dim=-1)
    return pose, dynamic


def sequence_vectors(pooled_series, mode):
    """Retain multiscale trajectory activity while pooling an equal number of clips."""
    pose, dynamic = signals(pooled_series)
    chunks = []
    # Coarse differences retain direction/timing cues at 0.13 and 0.53 s lags.
    for lag in (2, 8):
        change = pose[..., lag:, :] - pose[..., :-lag, :]
        chunks.append(change.abs().mean((1, 2)))
        chunks.append((change.square().mean((1, 2)) + 1e-8).sqrt())
    # Within-clip serial modulation separates sustained movement from brief bursts.
    centered = dynamic - dynamic.mean(2, keepdim=True)
    normalizer = centered.square().mean((1, 2)).clamp_min(1e-5)
    for lag in (1, 4, 8):
        chunks.append((centered[..., lag:, :] * centered[..., :-lag, :]).mean((1, 2)) / normalizer)
    chunks.append(dynamic.mean((1, 2)))
    if mode == "temporal_and_posture":
        chunks.extend((pose.mean((1, 2)), (pose.var((1, 2), unbiased=False) + 1e-8).sqrt()))
    elif mode != "temporal":
        raise ValueError(f"Unknown feature mode: {mode}")
    return torch.cat(chunks, dim=1)


class PairedTemporalProbe(nn.Module):
    """Frozen differentiable kernel classifier with explicit actor references."""

    def __init__(self, mode, bandwidth, mean, scale, examples, coefficients):
        super().__init__()
        self.mode = mode
        self.bandwidth = bandwidth
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.register_buffer("examples", examples)
        self.register_buffer("coefficients", coefficients)

    def reference(self, neutral_series):
        """Accept concatenated [B, clips, T, C] or separate [B, takes, clips, T, C] takes."""
        if neutral_series.ndim == 5:
            batch, takes = neutral_series.shape[:2]
            return sequence_vectors(pool_series(neutral_series.flatten(0, 1)), self.mode).reshape(batch, takes, -1).mean(1)
        return sequence_vectors(pool_series(neutral_series), self.mode)

    def predict_relative(self, vectors):
        design = standardize(vectors, self.mean, self.scale)
        return radial_kernel(design, self.examples, self.bandwidth) @ self.coefficients

    def forward(self, query_series, references):
        query = sequence_vectors(pool_series(query_series), self.mode)
        return self.predict_relative(query - references)


def standardize(values, mean, scale):
    return ((values - mean) / scale).clamp(-7, 7) / values.shape[-1] ** 0.5


def radial_kernel(a, b, bandwidth):
    return torch.exp(-torch.cdist(a, b).square() / (2 * bandwidth ** 2))


def class_ids(rows):
    return torch.tensor([row["pilot_class"] for row in rows], dtype=torch.long)


def fit_head(mode, features, rows, bandwidth, ridge):
    values = torch.cat(tuple(features.values()))
    means, scale = values.mean(0), values.std(0, unbiased=False).clamp_min(1e-5)
    design = standardize(values, means, scale)
    classes = len(TAXONOMY)
    labels = class_ids(rows).repeat(len(features))
    counts = Counter((row["emotion"], row["speaker_id"]) for row in rows)
    speakers = Counter(emotion for emotion, _ in counts)
    weight = torch.tensor([1 / (speakers[row["emotion"]] * counts[(row["emotion"], row["speaker_id"])])
                           for row in rows], dtype=values.dtype).repeat(len(features))
    weight /= weight.mean()
    gram = radial_kernel(design, design, bandwidth)
    gram.diagonal().add_(ridge / weight)
    targets = F.one_hot(labels, classes).to(design.dtype)
    coeff = torch.linalg.solve(gram, targets)
    return PairedTemporalProbe(mode, bandwidth, means, scale, design, coeff).eval()


def evaluate_head(head, features, rows, *, details=False):
    truth = class_ids(rows)
    reports = {}
    for domain, vectors in features.items():
        predicted = head.predict_relative(vectors).argmax(1)
        reports[domain] = metrics(predicted, truth)
        if details:
            reports[domain]["by_speaker"] = {}
            for speaker in sorted({row["speaker_id"] for row in rows}, key=int):
                mask = torch.tensor([row["speaker_id"] == speaker for row in rows])
                reports[domain]["by_speaker"][speaker] = metrics(predicted[mask], truth[mask])
            reports[domain]["predictions"] = [{"recording_id": row["recording_id"], "emotion": row["emotion"],
                                                 "prediction": TAXONOMY[index]}
                                                for row, index in zip(rows, predicted.tolist())]
    return reports


def select_settings(features, rows, folds):
    trials = []
    for mode, domains in features.items():
        for bandwidth in BANDWIDTHS:
            for ridge in RIDGES:
                fold_scores = []
                for fit_indices, score_indices, _ in folds:
                    fit = {domain: values[fit_indices] for domain, values in domains.items()}
                    score = {domain: values[score_indices] for domain, values in domains.items()}
                    head = fit_head(mode, fit, [rows[i] for i in fit_indices], bandwidth, ridge)
                    metrics_by_domain = evaluate_head(head, score, [rows[i] for i in score_indices])
                    ba = min(result["balanced_accuracy"] for result in metrics_by_domain.values())
                    recall = min(min(result["recall"].values()) for result in metrics_by_domain.values())
                    fold_scores.append({"balanced_accuracy": ba, "min_class_recall": recall})
                selection = sum(item["balanced_accuracy"] + 0.15 * item["min_class_recall"] for item in fold_scores) / len(folds)
                trials.append({"mode": mode, "bandwidth": bandwidth, "ridge": ridge,
                               "training_fold_scores": fold_scores, "selection_score": selection})
    return max(trials, key=lambda item: item["selection_score"]), trials


def feature_views(queries, references, extractor, model, config, device, tag):
    rows = queries + [row for matches in references.values() for row in matches]
    index = {row["recording_id"]: i for i, row in enumerate(rows)}
    if len(index) != len(rows):
        raise ValueError("Neutral reference and query recordings overlap")
    extracted = extract(rows, extractor, model, config, device, config.fps, tag)
    output = {mode: {} for mode in FEATURE_MODES}
    for mode, views in output.items():
        for domain, features in extracted.items():
            values = sequence_vectors(features["temporal"], mode)
            person = {speaker: values[[index[row["recording_id"]] for row in matches]].mean(0)
                      for speaker, matches in references.items()}
            views[domain] = values[:len(queries)] - torch.stack([person[row["speaker_id"]] for row in queries])
    return output


def load_temporal_probe(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["experiment"] != EXPERIMENT or tuple(checkpoint["taxonomy"]) != TAXONOMY:
        raise ValueError("Incompatible paired temporal probe checkpoint")
    state = checkpoint["state"]
    model = PairedTemporalProbe(checkpoint["mode"], checkpoint["bandwidth"], state["mean"], state["scale"],
                                state["examples"], state["coefficients"])
    return model.to(device).eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/limb_reconstruction/last.pt"))
    parser.add_argument("--labels", type=Path, default=Path("manifests/emotion_audit"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if any(args.run_dir.iterdir()):
        parser.error("Use an empty run directory")
    torch.set_num_threads(3)
    device = torch.device(args.device)
    model, frozen = load_baseline(args.baseline, device)
    config = SimpleNamespace(frames=128, clips=12, extract_batch=8, fps=frozen["config"]["motion"]["target_fps"],
                             baseline_window=frozen["config"]["motion"]["window_frames"])
    datasets = [VerifiedMotionDataset(frozen["cache_root"], split, args.labels, config.frames, config.frames)
                for split in ("beat_train", "beat_validation")]
    require_disjoint(*datasets)
    base_train, base_val = (scripted_rows(dataset) for dataset in datasets)
    included, excluded_prompts = prompt_indices(base_train, base_val)
    train, train_ref, unused_train = reserve_references(pilot_rows([base_train[i] for i in included]), TRAIN_REFERENCE_PROMPTS)
    val, val_ref, unused_val = reserve_references(pilot_rows(base_val), VALIDATION_REFERENCE_PROMPTS)
    folds = tuple(inner_folds(train))
    protocol = {"experiment": EXPERIMENT, "taxonomy": TAXONOMY, "gate": PROBE_GATE,
                "inference_protocol": "two explicitly supplied neutral recordings from the query speaker",
                "selection": "three strict training-only folds; maximize average lower-domain BA + 0.15 times minimum recall",
                "grid": {"mode": FEATURE_MODES, "bandwidth": BANDWIDTHS, "ridge": RIDGES},
                "train_query_counts": dict(Counter(row["emotion"] for row in train)),
                "validation_query_counts": dict(Counter(row["emotion"] for row in val)),
                "validation_query_recordings": [row["recording_id"] for row in val],
                "validation_held_prompt_ids": excluded_prompts, "test_evaluated": False,
                "references": {"train": {s: [row["recording_id"] for row in matches] for s, matches in train_ref.items()},
                               "validation": {s: [row["recording_id"] for row in matches] for s, matches in val_ref.items()}},
                "excluded_without_references": {"train": unused_train, "validation": unused_val},
                "training_folds": [metadata for _, _, metadata in folds], "baseline_sha256": file_hash(args.baseline),
                "label_index_sha256": {name: data.label_index_sha256 for name, data in zip(("train", "validation"), datasets)}}
    write_report(args.run_dir / "protocol.json", protocol)
    print(f"Fit {len(train)} training recordings, score {len(val)} separately calibrated recordings", flush=True)
    skeleton = json.loads((PROJECT_ROOT / frozen["config"]["skeleton"]).read_text(encoding="utf-8"))
    extractor = MotionFeatures(skeleton, config.fps).to(device)
    source = feature_views(train, train_ref, extractor, model, config, device, "paired temporal train")
    chosen, trials = select_settings(source, train, folds)
    audit = fit_head(chosen["mode"], source[chosen["mode"]], train, chosen["bandwidth"], chosen["ridge"])
    path = args.run_dir / "temporal_probe.pt"
    save_checkpoint({"experiment": EXPERIMENT, "taxonomy": TAXONOMY, "mode": chosen["mode"],
                     "bandwidth": chosen["bandwidth"], "state": audit.state_dict(), "protocol": protocol}, path)
    validation = feature_views(val, val_ref, extractor, model, config, device, "paired temporal validation")
    scores = evaluate_head(audit, validation[chosen["mode"]], val, details=True)
    output = {**protocol, "selected": chosen, "train_trials": trials, "validation": scores,
              "passed": passes(scores), "checkpoint_sha256": file_hash(path)}
    write_report(args.run_dir / "report.json", output)
    for domain, score in scores.items():
        print(f"{domain}: BA={score['balanced_accuracy']:.3f}; recalls={score['recall']}", flush=True)
    print(f"Independent paired probe passed: {output['passed']}", flush=True)


if __name__ == "__main__":
    main()
