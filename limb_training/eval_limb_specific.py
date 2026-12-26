"""Score fixed arm-specific variants. Combine two completed tests with python -m limb_training.eval_limb_specific."""
from pathlib import Path
import re

import numpy as np
import torch

from limb_training import evaluate_separated as prior, emotion_motion_eval as motion, speech_metrics as speech
from limb_training.compare_speech_models import RESAMPLES, SEED
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.embedding_evidence import strength
from limb_training.evaluate_emotional_direct import write
from limb_training.evaluate_separated import SEEDS, SWAPS, _avg, _read
from limb_training.speech_pairs import JOINTS


OUT = PROJECT_ROOT / "runs/limb_specific"
CONTROLS = ("separated", "off", "global", "shuffled")
MODELS = ("limb", *CONTROLS)
ARMS = ("left", "right")
PROTOCOL = {
    **prior.PROTOCOL,
    "intensity": "Mean speed and wrist spread per recording averaged over seeds before computing "
                 "0.5 * (log(speed m/s + 0.02) + log(RMS spread m + 0.01)). Both uses bilateral means. "
                 "Left minus right subtracts the two arm-specific log intensities. Correlate generated "
                 "and recorded intensity across recordings after removing each speaker's mean per subset.",
    "intensity_uncertainty": "Percentile intervals from 5000 paired resamples within speakers, "
                             "re-centering both signals for every draw. Each recording carries both "
                             "seeds. No multiple comparison adjustment. Undefined values omitted.",
    "arms": "Anatomical side follows BEAT bone names. Dominance agreement is the fraction of non-tied "
            "recorded clips whose raw left-minus-right sign is correctly predicted. A predicted tie "
            "counts as a miss. MAE is in log intensity units before centering.",
    "controls": "Separated is the prior checkpoint. Off removes modulation. Global applies the earlier "
                "single regression gain to the new latent motion. Shuffled reassigns a different "
                "recording's vector within speaker. Same-audio swaps use training class mean vectors.",
}


def _arms(poses, lengths):
    # The two endpoints are in rig order, which is right, left on the current BEAT skeleton.
    joints = _read(PROJECT_ROOT / "assets/skeletons/beat_skeleton.json")["joints"]
    mapping = [0, *JOINTS]
    names = [joints[mapping[j]]["name"] for j in speech._rig()[2]]
    order = [names.index(side.title() + "Hand") for side in ARMS]
    xyz = motion._wrists(poses, int(np.sum(lengths)))[:, order]
    result = []
    for clip in np.split(xyz, np.cumsum(lengths)[:-1]):
        speed = np.linalg.norm(np.diff(clip, axis=0), axis=-1).mean(0) * speech.FPS
        spread = np.sqrt(clip.var(axis=0).sum(-1)) * 1000
        row = {}
        for i, side in enumerate(ARMS):
            row[side + "_speed_m_s"] = float(speed[i])
            row[side + "_spread_mm"] = float(spread[i])
        result.append(row)
    return result


def _baseline(seed, data, cache):
    _, previous, reference = prior._check_cohort(seed, data, cache)
    folder = prior.OUT / str(seed) / "test"
    summary = _read(folder / "summary.json")
    checkpoint = file_hash(folder.parent / "separated.pt")
    if (summary["seed"] != seed or summary["split"] != "test" or
            summary["details_sha256"] != file_hash(folder / "per_recording.json") or
            _read(folder / "provenance.json")["model"] != checkpoint or
            any(summary[k] != previous[k] for k in
                ("manifest", "condition_sha256", "speakers", "recordings", "label_counts"))):
        raise ValueError("Different separated checkpoint or archive")
    return reference, summary, checkpoint, _read(folder / "per_recording.json")["separated"]


def _interval(samples):
    valid = samples[np.isfinite(samples)]
    return dict(valid_resamples=len(valid),
                interval_95=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None)


def _paired(details, scores):
    """Carry both training runs together through the same within-speaker-and-emotion resamples."""
    draws = prior._draws(details[0]["separated"])
    boot = {}
    for name in MODELS:
        runs = []
        for seed_rows in details:
            rows = seed_rows[name]
            b = prior._bootstrap(rows, draws)
            wrist = np.array([r["wrist_error_mm"] for r in rows])
            b["wrist_error_mm"] = np.median(wrist[draws], axis=1)
            runs.append(b)
        boot[name] = {k: np.mean([b[k] for b in runs], axis=0) for k in runs[0]}
    results = {}
    for name in CONTROLS:
        item = {}
        for k in boot[name]:
            a, b = scores["limb"][k], scores[name][k]
            paired = np.array([[r[k] if r[k] is not None else np.nan for r in run["limb"]]
                               for run in details]) - np.array([[r[k] if r[k] is not None else np.nan
                                                               for r in run[name]] for run in details])
            change = paired.mean(axis=0) * prior.DIRECTION[k]
            item[k] = dict(aggregate_delta=a-b if None not in (a, b) else None,
                           wins=int((change > 0).sum()), losses=int((change < 0).sum()),
                           ties=int((change == 0).sum()), n=int(np.isfinite(change).sum()),
                           **_interval(boot["limb"][k] - boot[name][k]))
        results["limb_minus_" + name] = item
    return results


def _centered_correlations(signals, groups, rng, samples):
    """Match the recording-level bootstrap used by embedding_evidence.estimates."""
    draws = np.empty((samples+1, len(groups)), dtype=np.int32)
    cuts = []
    start = 0
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        block = slice(start, start+len(ids))
        draws[0, block] = ids
        draws[1:, block] = rng.choice(ids, (samples, len(ids)))
        cuts.append(block)
        start += len(ids)

    def normalized(values):
        x = np.array(values, dtype=np.float64)[draws]
        for part in cuts:
            x[:, part] -= x[:, part].mean(axis=1, keepdims=True)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return np.divide(x, norm, out=np.full_like(x, np.nan), where=norm > 1e-12)

    def estimates(series):
        target = normalized(series["recorded"])
        corr = {name: np.sum(normalized(series[name]) * target, axis=1) for name in MODELS}
        for name in CONTROLS:
            corr["limb_minus_" + name] = corr["limb"] - corr[name]
        return {name: dict(estimate=float(vals[0]) if np.isfinite(vals[0]) else None,
                           **(_interval(vals[1:]) if samples else {})) for name, vals in corr.items()}

    return {key: estimates(values) for key, values in signals.items()}


def _intensity(details, samples=RESAMPLES):
    rows = details[0]["separated"]
    speakers = np.array([r["speaker_id"] for r in rows])
    scripted = np.array([bool(re.search(r"_0_\d+_\d+$", r["recording_id"])) for r in rows])
    records = {"recorded": [rows], **{m: [run[m] for run in details] for m in MODELS}}
    signals = {k: {} for k in ("both", *ARMS, "left_minus_right")}
    for name, runs in records.items():
        for arm in ("both", *ARMS):
            prefix = ("true_" if name == "recorded" else "") + ("" if arm == "both" else arm + "_")
            speed, spread = [np.mean([[r[prefix + k] for r in run] for run in runs], axis=0)
                             for k in ("speed_m_s", "spread_mm")]
            signals[arm][name] = strength(speed, spread)
        signals["left_minus_right"][name] = signals["left"][name] - signals["right"][name]
    rng = np.random.default_rng(SEED)
    result = {}
    for sample, mask in (("all", np.ones(len(rows), dtype=bool)), ("scripted", scripted)):
        restricted = {k: {m: a[mask] for m, a in d.items()} for k, d in signals.items()}
        summary = _centered_correlations(restricted, speakers[mask], rng, samples)
        diff = restricted["left_minus_right"]
        real = diff["recorded"]
        keep = np.abs(real) > 1e-12
        summary["imbalance"] = {}
        for name in records:
            delta = diff[name]
            summary["imbalance"][name] = dict(
                mean_abs_log_difference=float(np.abs(delta).mean()),
                mae=float(np.abs(real - delta).mean()),
                dominance_agreement=float(np.mean((real[keep] * delta[keep]) > 0)) if keep.any() else None,
                valid_dominance=int(keep.sum()))
        result[sample] = dict(n=int(mask.sum()), **summary)
    return result


def _contrasts(reports):
    result = {}
    for emotion in ("sadness", "happiness"):
        table = {}
        for name in ("recorded", *MODELS):
            key = "separated" if name == "recorded" else name
            field = "true_speed_m_s" if name == "recorded" else "speed_m_s"
            rows = [r["models"][key]["vs_neutral"]["by_emotion_and_speaker"][emotion] for r in reports]
            values = {s: [x[s][field] for x in rows] for s in rows[0]}
            table[name] = dict(mean=float(np.mean(list(values.values()))), by_speaker_and_seed=values)
        result[emotion] = table
    return result


def evaluate(seed, data, cache, predictions, output_dir):
    """Score supplied raw 15 Hz [T,16,6] rotations after checkpoint selection."""
    torch.set_num_threads(4)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = data["motion"].reshape(-1, len(JOINTS), 6)
    if not np.isfinite(target).all() or set(MODELS + SWAPS) - predictions.keys():
        raise ValueError("Missing finite reference motion or control predictions")
    reference, old, checkpoint, saved_rows = _baseline(seed, data, cache)
    report = {k: old[k] for k in ("manifest", "condition_sha256", "speakers", "recordings",
                                   "label_counts", "shuffle", "seed", "split")}
    report.update(models={}, metrics={}, protocol=PROTOCOL, previous_checkpoint=checkpoint)
    actual = _arms(target, data["lengths"])
    details = {}
    for name in ("separated", "limb", "off", "global", "shuffled"):
        scores = prior._measure(predictions[name], target, reference, data, cache["labels"])
        rows = details[name] = scores.pop("per_recording")
        if name == "separated":
            # The same checkpoint, crop, smoothing, projection and reference pose must reproduce
            # every archived per-recording score, including all pause counts.
            if rows != saved_rows:
                prior._check_baseline(rows, saved_rows)
                raise ValueError("Recomputed separated rows differ from the saved evaluation")
        predicted = _arms(predictions[name], data["lengths"])
        for row, measures, truth in zip(rows, predicted, actual):
            row.update(measures)
            row.update({"true_" + k: v for k, v in truth.items()})
        report["models"][name] = scores
        brief = report["metrics"][name] = prior._metrics(scores)
        print(seed, name, {k: round(brief[k], 5) if brief[k] is not None else None
                           for k in ("timing_corr", "pause_f1", "wrist_error_mm")}, flush=True)
    report["same_audio"] = motion.swaps({k: predictions[k] for k in SWAPS},
                                        data["lengths"], data["speakers"], data["recordings"])
    report["intensity"] = _intensity([details], samples=0)
    report["scripted_speed_delta_m_s"] = _contrasts([report])
    report["paired"] = _paired([details], report["metrics"])
    write(output_dir / "per_recording.json", details)
    report["details_sha256"] = file_hash(output_dir / "per_recording.json")
    write(output_dir / "summary.json", report)
    return report


def main():
    """Combine the two independently frozen runs and compute paired uncertainty."""
    reports, details = [], []
    for seed in SEEDS:
        path = OUT / str(seed) / "test"
        summary = _read(path / "summary.json")
        if (summary["seed"] != seed or summary["split"] != "test"
                or summary["previous_checkpoint"] != file_hash(prior.OUT / str(seed) / "separated.pt")
                or summary["details_sha256"] != file_hash(path / "per_recording.json")):
            raise ValueError(f"Stale test results for {seed}")
        reports.append(summary)
        details.append(_read(path / "per_recording.json"))
    keys = ("manifest", "condition_sha256", "speakers", "recordings", "label_counts", "shuffle", "protocol")
    if any(reports[0][k] != reports[1][k] for k in keys):
        raise ValueError("Inconsistent evaluation cohorts or protocols")
    fields = ("recording_id", "speaker_id", "frames", "emotion", "true_active_fraction",
              "true_left_speed_m_s", "true_right_speed_m_s", "true_left_spread_mm", "true_right_spread_mm")
    expected = details[0]["separated"]
    for run in details:
        for model in MODELS:
            if len(run[model]) != len(expected) or any(
                    a[k] != b[k] for a, b in zip(expected, run[model]) for k in fields):
                raise ValueError("Unmatched recording rows across models or runs")
    report = {k: reports[0][k] for k in keys}
    report.update(seeds=list(SEEDS), models=_avg([r["metrics"] for r in reports]),
                  per_seed={str(r["seed"]): r["metrics"] for r in reports},
                  same_audio=_avg([r["same_audio"]["pairs"] for r in reports]),
                  scripted_speed_delta_m_s=_contrasts(reports), intensity=_intensity(details))
    report["paired"] = _paired(details, report["models"])
    report["aggregation"] = ("Average scores across seeds except recording-level intensity, which averages "
                             "speed and spread before taking logs. Keep both runs together when resampling.")
    for tag in ("all", "scripted"):
        stats = report["intensity"][tag]
        print(tag, stats["n"], {k: stats[k]["limb"] for k in ("both", *ARMS, "left_minus_right")})
    write(OUT / "comparison.json", report)
    return report


if __name__ == "__main__":
    main()
