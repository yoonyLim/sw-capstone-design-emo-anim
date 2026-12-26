"""Compare absolute motion descriptors with a separately supplied neutral reference."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
import torch

from limb_training.conditioned import load_baseline
from limb_training.conditioned_data import VerifiedMotionDataset
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.recording_features import CHAINS, DIRECTION_PAIRS, LOWER_BODY, MotionFeatures, UPPER_BODY
from limb_training.train_conditioned import require_disjoint, save_checkpoint
from limb_training.train_recording_probe import extract, prompt_indices, scripted_rows
from limb_training.train_three_class import TAXONOMY, metrics, pilot_rows, write_report


TRAIN_REFERENCE_PROMPTS = (17, 18)
VALIDATION_REFERENCE_PROMPTS = (13, 14)
L2_GRID = (0.02, 0.10, 0.50, 2.00)
EXPERIMENT = "speaker_relative_neutral_reference_v1"


def group_key(row):
    return (row["prompt_start"], row["prompt_end"])


def reserve_references(rows, prompts):
    """Pick fixed calibration recordings by prompt, before scoring any queried clip."""
    by_speaker = {}
    for row in rows:
        by_speaker.setdefault(row["speaker_id"], []).append(row)
    queries, references, excluded = [], {}, {}
    reference_keys = {(prompt, prompt) for prompt in prompts}
    for speaker, candidates in by_speaker.items():
        possible = [row for row in candidates if group_key(row) in reference_keys]
        if len(possible) != len(reference_keys) or {group_key(row) for row in possible} != reference_keys:
            excluded[speaker] = len(candidates)
            continue
        if any(row["emotion"] != "neutral" for row in possible):
            raise ValueError(f"Reference protocol selected a nonneutral recording for speaker {speaker}")
        references[speaker] = possible
        queries.extend(row for row in candidates if group_key(row) not in reference_keys)
    if not queries or {row["emotion"] for row in queries} != set(TAXONOMY):
        raise ValueError("Reference protocol produced an empty query class")
    return queries, references, excluded


def descriptors(series):
    """Compact pose and dynamics for neck, torso, upper arms, elbows and wrists."""
    # The recording feature layout is position, direction, bend, reach, wrist spread,
    # speed and acceleration. Work in the canonical pelvis-relative frame.
    names = UPPER_BODY + LOWER_BODY
    points = len(names)
    directions = 3 * len(DIRECTION_PAIRS)
    chains = len(CHAINS)
    position, direction, bend, reach, spread, speed, acceleration = series.split(
        (3 * points, directions, chains, chains, 1, points, points), dim=-1)
    position = position.reshape(*position.shape[:-1], points, 3)
    important = [names.index(name) for name in ("Spine3", "Head", "LeftArm", "RightArm",
                                                "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")]
    # Torso/head direction, elbow bend, arm reach, wrist spread and relative joint height/depth.
    pose = torch.cat((position[..., important, 1:].flatten(-2), direction[..., :6],
                      bend[..., [0, 2]], reach[..., [0, 2]], spread), dim=-1)
    motion = torch.cat((torch.log1p(speed[..., important]), torch.log1p(acceleration[..., important])), dim=-1)
    # Each recording contributes the same number and length of motion excerpts.
    pose, motion = pose.flatten(1, 2), motion.flatten(1, 2)
    return torch.cat((pose.median(1).values, pose.std(1, unbiased=False),
                      motion.mean(1), torch.quantile(motion, 0.9, dim=1)), dim=-1)


def feature_views(queries, references, extractor, baseline, config, device, tag):
    unique_references = [row for candidates in references.values() for row in candidates]
    rows = queries + unique_references
    index = {row["recording_id"]: i for i, row in enumerate(rows)}
    if len(index) != len(rows):
        raise ValueError("A query also appears among the neutral reference recordings")
    groups = extract(rows, extractor, baseline, config, device, config.fps, tag)
    result = {"absolute": {}, "relative": {}}
    for domain, channels in groups.items():
        values = descriptors(channels["temporal"])
        reference_values = {speaker: values[[index[row["recording_id"]] for row in matches]].mean(0)
                            for speaker, matches in references.items()}
        anchors = torch.stack([reference_values[row["speaker_id"]] for row in queries])
        result["absolute"][domain] = values[:len(queries)].numpy()
        result["relative"][domain] = (values[:len(queries)] - anchors).numpy()
    return result


def inner_folds(rows):
    """Hold out both speakers and prompt ranges within training for regularization selection."""
    speakers = sorted({row["speaker_id"] for row in rows}, key=int)
    prompts = {label: sorted({group_key(row) for row in rows if row["emotion"] == label}) for label in TAXONOMY}
    for fold in range(3):
        held_speakers = set(speakers[fold::3])
        held_ranges = [span for ranges in prompts.values() for span in ranges[fold::3]]
        held_prompt_ids = {prompt for start, stop in held_ranges for prompt in range(start, stop + 1)}
        fit, score = [], []
        for i, row in enumerate(rows):
            speaker_held = row["speaker_id"] in held_speakers
            prompt_held = not held_prompt_ids.isdisjoint(range(row["prompt_start"], row["prompt_end"] + 1))
            if speaker_held and prompt_held:
                score.append(i)
            elif not speaker_held and not prompt_held:
                fit.append(i)
        if any({rows[i]["emotion"] for i in group} != set(TAXONOMY) for group in (fit, score)):
            raise ValueError(f"Inner speaker and prompt fold {fold + 1} has insufficient class coverage")
        yield fit, score, {"speakers": sorted(held_speakers, key=int), "prompt_ranges": sorted(held_ranges),
                           "fitting_recordings": len(fit), "scored_recordings": len(score)}


def fit_head(features, rows, l2):
    domains = len(features)
    values = np.concatenate(tuple(features.values())).astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite motion descriptors")
    mean, scale = values.mean(0), values.std(0).clip(min=1e-6)
    design = np.column_stack((((values - mean) / scale).clip(-8, 8), np.ones(len(values))))
    labels = np.tile([row["pilot_class"] for row in rows], domains)
    counts = Counter((row["emotion"], row["speaker_id"]) for row in rows)
    class_speakers = Counter(key[0] for key in counts)
    weights = np.tile([1 / (class_speakers[row["emotion"]] * counts[row["emotion"], row["speaker_id"]])
                       for row in rows], domains)
    weights /= weights.sum()
    targets = np.eye(len(TAXONOMY))[labels]

    def loss_and_derivative(params):
        coefficients = params.reshape(design.shape[1], len(TAXONOMY))
        logits = design @ coefficients
        loss = weights @ (logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels])
        loss += l2 * np.square(coefficients[:-1]).sum() / 2
        gradient = design.T @ ((softmax(logits, axis=1) - targets) * weights[:, None])
        gradient[:-1] += l2 * coefficients[:-1]
        return loss, gradient.ravel()

    fitted = minimize(loss_and_derivative, np.zeros(design.shape[1] * len(TAXONOMY)),
                      jac=True, method="L-BFGS-B", options={"maxiter": 300})
    if not fitted.success:
        raise RuntimeError(f"Logistic regression did not converge: {fitted.message}")
    return {"mean": mean, "scale": scale, "coef": fitted.x.reshape(design.shape[1], len(TAXONOMY)), "l2": l2}


def evaluate(model, features, rows, details=False):
    truth = torch.tensor([row["pilot_class"] for row in rows], dtype=torch.long)
    scores = {}
    for domain, values in features.items():
        design = np.column_stack((((values - model["mean"]) / model["scale"]).clip(-8, 8), np.ones(len(values))))
        probs = softmax(design @ model["coef"], axis=1)
        predicted = torch.from_numpy(probs.argmax(1))
        scores[domain] = metrics(predicted, truth)
        if details:
            scores[domain]["by_speaker"] = {}
            for speaker in sorted({row["speaker_id"] for row in rows}, key=int):
                select = torch.tensor([row["speaker_id"] == speaker for row in rows])
                scores[domain]["by_speaker"][speaker] = metrics(predicted[select], truth[select])
            scores[domain]["predictions"] = [
                {"recording_id": row["recording_id"], "emotion": row["emotion"], "prediction": TAXONOMY[estimate],
                 "probabilities": dict(zip(TAXONOMY, probabilities.tolist()))}
                for row, estimate, probabilities in zip(rows, predicted.tolist(), probs)
            ]
    return scores


def select_l2(features, rows, folds):
    trials = []
    for l2 in L2_GRID:
        scores = []
        for fit_index, score_index, _ in folds:
            fit = fit_head({domain: values[fit_index] for domain, values in features.items()},
                           [rows[i] for i in fit_index], l2)
            fold_scores = evaluate(fit, {domain: values[score_index] for domain, values in features.items()},
                                   [rows[i] for i in score_index])
            scores.append(min(score["balanced_accuracy"] for score in fold_scores.values()))
        trials.append({"l2": l2, "fold_lower_domain_balanced_accuracy": scores, "mean": float(np.mean(scores))})
    return max(trials, key=lambda trial: (trial["mean"], trial["l2"]))["l2"], trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/limb_reconstruction/last.pt"))
    parser.add_argument("--labels", type=Path, default=Path("manifests/emotion_audit"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if any(args.run_dir.iterdir()):
        parser.error("Use an empty output directory")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    baseline, checkpoint = load_baseline(args.baseline, device)
    motion = checkpoint["config"]["motion"]
    config = SimpleNamespace(frames=128, clips=12, extract_batch=4,
                             fps=motion["target_fps"], baseline_window=motion["window_frames"])
    datasets = [VerifiedMotionDataset(checkpoint["cache_root"], split, args.labels, config.frames, config.frames)
                for split in ("beat_train", "beat_validation")]
    require_disjoint(*datasets)
    raw_train, raw_validation = (scripted_rows(dataset) for dataset in datasets)
    training_indices, held_prompt_ids = prompt_indices(raw_train, raw_validation)
    train, train_refs, unused_train = reserve_references(pilot_rows([raw_train[i] for i in training_indices]), TRAIN_REFERENCE_PROMPTS)
    val, val_refs, unused_val = reserve_references(pilot_rows(raw_validation), VALIDATION_REFERENCE_PROMPTS)
    folds = tuple(inner_folds(train))
    protocol = {
        "experiment": EXPERIMENT, "inference_protocol": "two individually supplied neutral takes from the query speaker",
        "reference_selection": "fixed single prompts by split; verify neutral annotation; reference recordings disjoint from all queries",
        "train_reference_prompts": TRAIN_REFERENCE_PROMPTS, "validation_reference_prompts": VALIDATION_REFERENCE_PROMPTS,
        "validation_prompt_ids_excluded_from_training": held_prompt_ids,
        "original_three_class_gate_apply": False, "test_evaluated": False,
        "settings_selected_on": "three held-out speaker and prompt folds within pilot training only",
        "training_query_counts": dict(Counter(row["emotion"] for row in train)),
        "validation_query_counts": dict(Counter(row["emotion"] for row in val)),
        "excluded_query_speakers_without_calibration": {"train": unused_train, "validation": unused_val},
        "references": {"train": {s: [row["recording_id"] for row in matches] for s, matches in train_refs.items()},
                       "validation": {s: [row["recording_id"] for row in matches] for s, matches in val_refs.items()}},
        "training_folds": [record for _, _, record in folds],
        "baseline_sha256": file_hash(args.baseline),
        "annotated_index_sha256": {name: data.label_index_sha256 for name, data in zip(("train", "validation"), datasets)},
    }
    write_report(args.run_dir / "protocol.json", protocol)
    skeleton = json.loads((PROJECT_ROOT / checkpoint["config"]["skeleton"]).read_text(encoding="utf-8"))
    extractor = MotionFeatures(skeleton, config.fps).to(device)
    train_views = feature_views(train, train_refs, extractor, baseline, config, device, "training")
    validation_views = feature_views(val, val_refs, extractor, baseline, config, device, "validation")
    runs = {}
    models = {}
    for name in train_views:
        l2, trials = select_l2(train_views[name], train, folds)
        head = fit_head(train_views[name], train, l2)
        validation = evaluate(head, validation_views[name], val, details=True)
        runs[name] = {"chosen_l2": l2, "training_cv": trials, "validation": validation}
        models[name] = {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value for key, value in head.items()}
        for domain, score in validation.items():
            print(f"{name} {domain}: balanced_accuracy={score['balanced_accuracy']:.3f}, "
                  f"sadness_recall={score['recall']['sadness']:.3f}", flush=True)
    save_checkpoint({"protocol": protocol, "models": models, "taxonomy": TAXONOMY}, args.run_dir / "heads.pt")
    write_report(args.run_dir / "report.json", {**protocol, "status": "completed", "runs": runs})


if __name__ == "__main__":
    main()
