"""Evaluate actual wrist activity and timing from three frozen speech-to-motion systems."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from limb_training.compare_speech_models import interval
from limb_training.config import PROJECT_ROOT, file_hash, read_config, resolve
from limb_training.export_direct_speech import load as load_direct, predict
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.speech_metrics import ACTIVE_SPEED, FPS, _positions, _rig, evaluate
from limb_training.speech_pairs import JOINTS
from limb_training.train_direct_speech import read_pairs
from limb_training.train_latent_speech import load as load_latent


DIRECT = PROJECT_ROOT / "runs/direct_speech/multiscale/best.pt"
LATENT = PROJECT_ROOT / "runs/latent_speech/multiscale/best.pt"
CONDITIONS = ("aligned", "shifted_audio")
METRICS = {
    "activity_error": ("Absolute active fraction error", -1),
    "speed_error": ("Absolute speed ratio error from 1", -1),
    "timing_corr": ("Wrist speed correlation", 1),
    "audio_gain": ("Timing gain over shifted input", 1),
    "angle_deg": ("Joint angle error in degrees", -1),
    "wrist_error_mm": ("Wrist position error in mm", -1),
    "pause_f1": ("Pause F1", 1),
    "balanced_accuracy": ("Balanced accuracy", 1),
}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def classify(counts):
    """Active is the positive class. A missing denominator gives null, never an imputed zero."""
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    scores = {"counts": dict(counts), "intervals": tp + fp + fn + tn}
    for name, hits, extra, missed in (("active", tp, fp, fn), ("pause", tn, fn, fp)):
        scores[name + "_precision"] = ratio(hits, hits + extra)
        scores[name + "_recall"] = ratio(hits, hits + missed)
        scores[name + "_f1"] = ratio(2 * hits, 2 * hits + extra + missed)
    scores["balanced_accuracy"] = ((scores["active_recall"] + scores["pause_recall"]) / 2
                                   if tp + fn and tn + fp else None)
    return scores


@torch.inference_mode()
def active_labels(poses, lengths):
    """Apply the identical canonical FK, threshold and within-recording differencing as speech_metrics."""
    rig = _rig()
    positions = np.empty((len(poses), 2, 3), dtype=np.float64)
    for start in range(0, len(poses), 8192):
        rows = slice(start, start + 8192)
        matrices = rotation_6d_to_matrix(torch.tensor(poses[rows], dtype=torch.float64))
        positions[rows] = _positions(matrices, *rig).numpy()
    return [np.linalg.norm(np.diff(seq, axis=0), axis=-1).mean(1) * FPS > ACTIVE_SPEED
            for seq in np.split(positions, np.cumsum(lengths)[:-1])]


def median(values):
    valid = [x for x in values if x is not None]
    return float(np.median(valid)) if valid else None


def add_counts(result, generated, recorded):
    rows = result["per_recording"]
    if not len(rows) == len(generated) == len(recorded):
        raise ValueError("Recording count mismatch")
    for row, pred, truth in zip(rows, generated, recorded):
        if (len(pred) != row["frames"] - 1 or pred.shape != truth.shape
                or pred.mean() != row["active_fraction"] or truth.mean() != row["true_active_fraction"]):
            raise ValueError("Activity labels disagree with the baseline motion evaluator")
        tn, fp, fn, tp = np.bincount(2 * truth + pred, minlength=4).tolist()
        row["classification"] = classify(dict(tp=tp, fp=fp, fn=fn, tn=tn))
        row["speed_error"] = abs(row["speed_ratio"] - 1) if row["speed_ratio"] is not None else None
        row["activity_error"] = abs(row["active_fraction"] - row["true_active_fraction"])
    for speaker, summary in [(None, result["summary"]), *result["by_speaker"].items()]:
        subset = [r for r in rows if speaker is None or r["speaker_id"] == speaker]
        counts = Counter()
        for row in subset:
            counts.update(row["classification"]["counts"])
        summary["pooled"] = classify(counts)
        for field in ("speed_error", "activity_error"):
            summary[field] = median(r[field] for r in subset)


def add_audio_control(report):
    rows = report["aligned"]["per_recording"]
    for row, shifted in zip(rows, report["shifted_audio"]["per_recording"]):
        a, b = row["timing_corr"], shifted["timing_corr"]
        row["audio_gain"] = a - b if a is not None and b is not None else None
    aligned = report["aligned"]
    for speaker, summary in [(None, aligned["summary"]), *aligned["by_speaker"].items()]:
        gains = [r["audio_gain"] for r in rows if r["audio_gain"] is not None
                 and (speaker is None or r["speaker_id"] == speaker)]
        summary.update(audio_gain=median(gains), aligned_audio_wins=sum(g > 0 for g in gains),
                       valid_audio_pairs=len(gains))


def baseline_check(path, split, report):
    prior = json.loads((path.parent / f"{split}_metrics.json").read_text(encoding="utf-8"))
    for key in ("manifest", "checkpoint", "epoch", "split"):
        if prior[key] != report[key]:
            raise ValueError(f"Different baseline {key} for {path}")
    for condition in CONDITIONS:
        old_rows = prior[condition]["per_recording"]
        new_rows = report[condition]["per_recording"]
        if len(old_rows) != len(new_rows):
            raise ValueError("Baseline recording count mismatch")
        for old, new in zip(old_rows, new_rows):
            for key, value in old.items():
                if isinstance(value, float) and new[key] is not None:
                    if np.isclose(value, new[key], rtol=1e-6, atol=1e-7):
                        continue
                if value != new[key]:
                    raise ValueError(f"Prior {condition} {key} mismatch for {old['recording_id']} in {path}")


def evaluate_model(path, loader, split, data, target, labels, baseline):
    net, ckpt = loader(path)
    net.eval()
    meta = ckpt["settings"]
    cache = resolve(read_config(), "cache_root")
    for key in ("train", "validation"):
        if meta[key + "_manifest"] != file_hash(cache / f"beat_{key}.jsonl"):
            raise ValueError("The training or validation split changed")
    if (meta["joints"] != JOINTS or meta["features"] != str(data["features"]) or meta["fps"] != FPS
            or set(map(str, meta.get("train_speakers", []))) & set(data["speakers"])):
        raise ValueError("Check data provenance, feature definitions and held-out speakers")
    report = dict(split=split, manifest=str(data["manifest"]), checkpoint=file_hash(path),
                  settings=meta, epoch=ckpt["validation"]["epoch"])
    reference = ckpt["ym"].numpy().reshape(len(JOINTS), 6)
    sequences = np.split(data["speech"], np.cumsum(data["lengths"])[:-1])
    for condition in CONDITIONS:
        predictions = []
        for audio in sequences:
            if condition == "shifted_audio":
                audio = np.roll(audio, len(audio) // 2, axis=0)
            predictions.append(predict(net, ckpt, audio).numpy())
        pred = np.concatenate(predictions)
        scores = evaluate(pred, target, reference, data["lengths"], data["speakers"], data["recordings"])
        add_counts(scores, active_labels(pred, data["lengths"]), labels)
        report[condition] = scores
    add_audio_control(report)
    if baseline:
        baseline_check(path, split, report)
        report["baseline_reproduced"] = True
    return report


def paired(baseline, activity):
    if len(baseline["per_recording"]) != len(activity["per_recording"]):
        raise ValueError("Unmatched recording counts")
    rows = list(zip(baseline["per_recording"], activity["per_recording"]))
    for left, right in rows:
        for key in ("speaker_id", "recording_id", "frames", "true_active_fraction", "true_speed_m_s"):
            if left[key] != right[key]:
                raise ValueError(f"Unmatched reference {key}")
        for key in ("baseline_angle_deg", "baseline_wrist_error_mm"):
            if not np.isclose(left[key], right[key]):
                raise ValueError("Reference pose differs")

    def summarize(subset, bootstrap):
        result = {"recordings": len(subset)}
        for key, (_, direction) in METRICS.items():
            speakers, changes = [], []
            for left, right in subset:
                a, b = (row[key] if key in row else row["classification"][key] for row in (left, right))
                if a is not None and b is not None:
                    speakers.append(left["speaker_id"])
                    changes.append(b - a)
            metric = {"n": len(changes), "paired_delta": median(changes),
                      "activity_wins": sum(direction * d > 0 for d in changes),
                      "baseline_wins": sum(direction * d < 0 for d in changes)}
            if bootstrap and changes:
                metric["paired_delta_95_interval"] = interval(np.array(changes), np.array(speakers))
            result[key] = metric
        return result

    return {"summary": summarize(rows, True),
            "by_speaker": {speaker: summarize([p for p in rows if p[0]["speaker_id"] == speaker], False)
                           for speaker in baseline["by_speaker"]}}


def run(split, activity):
    from limb_training.train_activity_speech import load as load_activity

    data = read_pairs(split)
    target = data["motion"].reshape(-1, len(JOINTS), 6)
    labels = active_labels(target, data["lengths"])
    models = {}
    for key, path, loader in (("direct", DIRECT, load_direct), ("latent", LATENT, load_latent),
                              ("activity", activity, load_activity)):
        models[key] = evaluate_model(path, loader, split, data, target, labels, key != "activity")
        print(key, json.dumps(models[key]["aligned"]["summary"], allow_nan=False), flush=True)
    return {"split": split, "manifest": str(data["manifest"]), "threshold_m_s": ACTIVE_SPEED,
            "models": models, "paired": {name: paired(models[name]["aligned"], models["activity"]["aligned"])
                                         for name in ("direct", "latent")},
            "method": "The half-shift control reruns inference after rolling the input by half its duration. "
                      "audio_gain compares original and shifted input. timing_gain rolls generated speeds. "
                      "Pooled scores sum intervals across recordings. Active is positive. Null means undefined. "
                      "Paired deltas are medians of activity minus baseline per recording on aligned input. "
                      "Intervals use 5000 paired recording resamples within speaker with seed 2026."}


def fmt(value):
    return f"{value:.4f}" if value is not None else "undefined"


def markdown(report):
    models = report["models"]
    ref = models["direct"]["aligned"]["summary"]
    rows = [m["aligned"]["summary"] for m in models.values()]
    lines = [
        "# Speech-driven gesture activity", "",
        f"The {report['split']} split contains {ref['recordings']} recordings. Each system used the same "
        "speech inputs and 16 upper-body joints. Both baselines reproduced their previous recording scores.", "",
        "## Motion and synchrony", "",
        "The table gives medians across recordings. The last row counts recordings. Correlation compares "
        "wrist speeds smoothed over time. The control reruns each network with the speech features shifted "
        "by half of each recording. Higher correlation with the original input indicates closer timing.", "",
        "| Measure | Direct | Latent | Activity |", "|---|---:|---:|---:|",
    ]
    for key, label in (("active_fraction", "Active fraction"), ("activity_error", "Absolute active fraction error"),
                       ("speed_ratio", "Speed ratio to recorded motion"), ("speed_error", "Absolute ratio error from 1"),
                       ("timing_corr", "Wrist speed correlation"), ("shift", "Correlation with shifted speech"),
                       ("audio_gain", "Timing gain over shifted input"), ("wrist_error_mm", "Wrist error in mm"),
                       ("angle_deg", "Angle error in degrees")):
        values = ([m["shifted_audio"]["summary"]["timing_corr"] for m in models.values()]
                  if key == "shift" else [r[key] for r in rows])
        lines.append(f"| {label} | " + " | ".join(map(fmt, values)) + " |")
    lines.append("| Original speech improved timing | " + " | ".join(
        f"{r['aligned_audio_wins']}/{r['valid_audio_pairs']}" for r in rows) + " |")
    lines += [
        "", f"Recorded wrists were active for a median {ref['true_active_fraction']:.2%} of intervals. "
        f"The static training pose gave {ref['baseline_wrist_error_mm']:.2f} mm wrist error and "
        f"{ref['baseline_angle_deg']:.2f} degrees of angle error.", "",
        "## Activity of generated motion", "",
        f"An interval is active if the mean of the two wrist speed magnitudes exceeds {ACTIVE_SPEED} m/s. "
        "The labels come from the final generated and recorded motion sampled at 15 Hz. These scores pool "
        "intervals across recordings, so longer recordings carry more weight. A pause here means low wrist "
        "speed. Active is positive. Undefined ratios have zero denominators.", "",
        "| Model | TP | FP | FN | TN | Active precision | Recall | F1 | Pause precision | Recall | F1 | Balanced accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in zip(models, rows):
        pooled = row["pooled"]
        counts = [str(pooled["counts"][k]) for k in ("tp", "fp", "fn", "tn")]
        scores = [fmt(pooled[k]) for k in ("active_precision", "active_recall", "active_f1", "pause_precision",
                                           "pause_recall", "pause_f1", "balanced_accuracy")]
        lines.append(f"| {name.title()} | " + " | ".join(counts + scores) + " |")
    lines += [
        "", "More predicted pauses can improve pause recall even if their timing is unrelated to speech. "
        "The shifted input provides a control for the same model. Balanced accuracy averages active and pause recall.",
        "", "| Model | Pause F1 | Shifted pause F1 | Balanced accuracy | Shifted balanced accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, model in models.items():
        scores = [fmt(model[cond]["summary"]["pooled"][k])
                  for k in ("pause_f1", "balanced_accuracy") for cond in CONDITIONS]
        lines.append(f"| {name.title()} | " + " | ".join(scores) + " |")
    lines += [
        "", "## Paired changes", "",
        "Each change is the median within-recording difference between the activity model and the named "
        "baseline. Higher correlations, F1 and balanced accuracy and lower errors count as wins. "
        "Undefined pairs are omitted. The 95% intervals use 5,000 paired recording resamples within each "
        "speaker and exclude uncertainty across new speakers and training seeds.", "",
        "| Baseline | Measure | Change | 95% interval | Activity wins |", "|---|---|---:|---:|---:|",
    ]
    for name, comparison in report["paired"].items():
        for key, (label, _) in METRICS.items():
            item = comparison["summary"][key]
            bounds = item.get("paired_delta_95_interval")
            ci = f"[{fmt(bounds[0])}, {fmt(bounds[1])}]" if bounds else "undefined"
            lines.append(f"| {name.title()} | {label} | {fmt(item['paired_delta'])} | {ci} | "
                         f"{item['activity_wins']}/{item['n']} |")
    lines += [
        "", "## Held-out speakers", "",
        "Activity, speed ratio, wrist error and timing are medians. Pause F1 and balanced accuracy pool intervals.", "",
        "| Speaker | Model | Recordings | Activity | Speed ratio | Wrist error in mm | Timing | Pause F1 | Balanced accuracy |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for speaker in models["direct"]["aligned"]["by_speaker"]:
        for name, model in models.items():
            row = model["aligned"]["by_speaker"][speaker]
            values = [row[k] for k in ("active_fraction", "speed_ratio", "wrist_error_mm", "timing_corr")]
            values.extend(row["pooled"][k] for k in ("pause_f1", "balanced_accuracy"))
            lines.append(f"| {speaker} | {name.title()} | {row['recordings']} | " +
                         " | ".join(map(fmt, values)) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--activity", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = run(args.split, args.activity)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, text in (("comparison.json", json.dumps(result, indent=2, allow_nan=False)),
                           ("comparison.md", markdown(result))):
        path = args.output_dir / filename
        path.write_text(text, encoding="utf-8")
        print(path)
