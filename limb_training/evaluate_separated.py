"""Paired test of separated timing, activity and emotion against frozen Direct baselines.

The caller supplies unstandardized 15 Hz rotations from each model, in matched
archive order. Run this module after scoring both seeds to pool the reports.
"""
import json
from pathlib import Path
import warnings

import numpy as np
import torch

from limb_training import emotion_motion_eval as motion, speech_metrics as speech
from limb_training.compare_speech_models import RESAMPLES, SEED
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.evaluate_activity import add_counts, classify
from limb_training.evaluate_emotional_direct import shuffle_indices, write
from limb_training.speech_pairs import JOINTS
from limb_training.train_audio_condition import EMOTIONS
from limb_training.train_emotional_direct import DEFAULT_DIR, ROOT


OUT = PROJECT_ROOT / "runs/separated"
SEEDS = (2026, 2027)
MODELS = ("audio", "current", "activity", "emotion", "separated", "shuffled")
SWAPS = ("neutral", "happiness", "sadness")
BASELINES = {"audio": "audio", "current": "embedding"}
PAIRS = [("separated", name) for name in MODELS if name != "separated"] + [
    ("activity", "audio"), ("emotion", "audio")]
DIRECTION = dict(timing_corr=1, pause_f1=1, wrist_error_mm=-1, spread_mae_mm=-1,
                 speed_mae_m_s=-1, activity_mae=-1)
PROTOCOL = {
    "motion": "Canonical BEAT rig with 16 projected upper-body rotations at 15 Hz. "
              "Root fixed. Scored before Unity silence and loop fades.",
    "timing": "Pearson correlation of mean bilateral wrist speed traces after 0.3 s Gaussian smoothing. "
              "Timing and position errors are medians across recordings. Undefined values are omitted.",
    "pause": "Pooled wrist speed at or below 0.05 m/s, excluding every recording boundary. "
             "Control rolls the predicted binary sequence by half its length within each recording.",
    "means": "Speed, active fraction and RMS wrist spread are equal-recording means. "
             "Macro errors weight each emotion equally. Scripted Sadness minus Neutral uses "
             "within-speaker mean differences averaged equally across speakers.",
    "pairing": "Wins compare per-recording scores with ties and undefined values excluded. "
               "The timing_wins field inside each model's summary is its own aligned versus "
               "time-shifted speed correlation. Cross-model wins are under paired. "
               "Bootstrap deltas compare aggregate scores on the same resampled recordings. "
               f"{RESAMPLES} paired resamples within speaker and emotion using seed {SEED}. "
               "Intervals condition on these speakers, training seeds and prompts.",
    "scope": "Held-out speakers, repeated prompts possible. No human recognition test.",
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_cohort(seed, data, cache):
    if seed not in SEEDS:
        raise ValueError("Unknown training seed")
    folder = ROOT if seed == 2026 else ROOT / "seed2027"
    prior = _read(folder / "test/comparison.json")
    speakers = np.unique(data["speakers"]).tolist()
    if (prior["split"] != "test" or prior["recordings"] != len(data["lengths"])
            or prior["speakers"] != speakers or prior["manifest"] != str(data["manifest"])
            or prior["condition_sha256"] != file_hash(DEFAULT_DIR / "test.npz")
            or not np.array_equal(cache["stops"] - cache["starts"], data["lengths"])
            or any(not np.array_equal(data[k], cache[k]) for k in ("speakers", "recordings"))):
        raise ValueError("Mismatched held-out cohort")
    with np.load(DEFAULT_DIR / "test.npz") as saved:
        for key in ("recordings", "speakers", "labels", "embedding", "starts", "stops"):
            if not np.array_equal(cache[key], saved[key]):
                raise ValueError(f"Changed held-out {key}")
    for mode in BASELINES.values():
        old = prior["models"][mode]
        if (old["settings"]["seed"] != seed
                or set(old["settings"]["train_speakers"]).intersection(speakers)
                or old["checkpoint"] != file_hash(folder / mode / "best.pt")):
            raise ValueError(f"Baseline provenance mismatch for {mode}")
    ck = torch.load(folder / "audio/best.pt", map_location="cpu", weights_only=True)
    return folder, prior, ck["ym"].numpy().reshape(len(JOINTS), 6)


def _check_baseline(rows, saved):
    if len(rows) != len(saved):
        raise ValueError("Different baseline recording count")
    for a, b in zip(rows, saved):
        if any(a[k] != b[k] for k in ("recording_id", "speaker_id", "frames")):
            raise ValueError("Different baseline recording or crop")
        for k in ("timing_corr", "wrist_error_mm", "speed_m_s", "true_speed_m_s",
                  "true_active_fraction", "angle_deg"):
            if a[k] != b[k] and (None in (a[k], b[k]) or not np.isclose(a[k], b[k], atol=1e-5, rtol=1e-5)):
                raise ValueError(f"Changed {k} for {a['recording_id']}")
        if a["classification"]["counts"] != b["classification"]["counts"]:
            raise ValueError(f"Changed baseline pause counts for {a['recording_id']}")


def _measure(pred, actual, reference, data, labels):
    """Reuse the same projected wrist tracks for pose, timing, pause and spread."""
    spans = motion._sequences(data["lengths"], data["speakers"], data["recordings"])
    if pred.shape != actual.shape or not np.isfinite(pred).all() or len(pred) != spans[-1].stop:
        raise ValueError("Expected finite matched [T,16,6] motion")
    errors, wrists = speech._frame_metrics(pred, actual, reference)
    rows, detected, measured = [], [], []
    shifted_counts = np.zeros(4, dtype=np.int64)
    for i, span in enumerate(spans):
        xyz = wrists[span]
        angle, _, position, baseline = errors[span].mean(0).tolist()
        a, b = (np.linalg.norm(np.diff(xyz, axis=0), axis=-1).mean(2) * speech.FPS > speech.ACTIVE_SPEED).T
        detected.append(a)
        measured.append(b)
        shifted_counts += np.bincount(2*b + np.roll(a, len(a)//2), minlength=4)
        rows.append(dict(recording_id=str(data["recordings"][i]), speaker_id=str(data["speakers"][i]),
                         frames=len(xyz), angle_deg=angle, wrist_error_mm=position,
                         baseline_wrist_error_mm=baseline, **speech._activity(xyz)))
    report = dict(summary=speech._summarize(rows), per_recording=rows,
                  by_speaker={s: speech._summarize([r for r in rows if r["speaker_id"] == s])
                              for s in sorted({r["speaker_id"] for r in rows})})
    add_counts(report, detected, measured)
    report["shifted_pause"] = classify(dict(zip(("tn", "fp", "fn", "tp"), shifted_counts.tolist())))
    for row, span, label in zip(rows, spans, labels):
        spread, truth = (motion._spread(wrists[span, i]) for i in (0, 1))
        row.update(emotion=EMOTIONS[label], spread_mm=spread, true_spread_mm=truth,
                   spread_mae_mm=abs(spread-truth), speed_mae_m_s=abs(row["speed_m_s"]-row["true_speed_m_s"]),
                   activity_mae=row["activity_error"], pause_f1=row["classification"]["pause_f1"])
    report.update(motion._summarize(rows), vs_neutral=motion._vs_neutral(rows),
                  mean_per_recording=motion._means(rows))
    return report


def _metrics(report):
    base = report["summary"]
    flat = {k: base[k] for k in ("timing_corr", "wrist_error_mm", "angle_deg", "baseline_wrist_error_mm")}
    flat.update({k: base["pooled"][k] for k in ("pause_f1", "pause_precision", "pause_recall",
                                               "active_recall", "balanced_accuracy")})
    flat.update({k: report["mean_per_recording"][k] for k in
                 ("speed_m_s", "true_speed_m_s", "active_fraction", "true_active_fraction",
                  "spread_mm", "true_spread_mm")})
    flat.update({"macro_" + k: report["macro"][k] for k in ("speed_mae_m_s", "activity_mae", "spread_mae_mm")})
    flat.update(shifted_pause_f1=report["shifted_pause"]["pause_f1"],
                mean_timing_corr=report["mean_per_recording"]["timing_corr"])
    return flat


def _draws(rows):
    rng = np.random.default_rng(SEED)
    blocks = {}
    for i, r in enumerate(rows):
        blocks.setdefault((r["speaker_id"], r["emotion"]), []).append(i)
    return np.hstack([rng.choice(ids, size=(RESAMPLES, len(ids))) for ids in blocks.values()])


def _bootstrap(rows, draws):
    timing = np.array([r["timing_corr"] for r in rows], dtype=float)
    counts = [r["classification"]["counts"] for r in rows]
    hits = np.array([2 * c["tn"] for c in counts])
    den = hits + np.array([c["fp"] + c["fn"] for c in counts])
    # A static output can leave entire resamples with no defined correlation.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        timing_sample = np.nanmedian(timing[draws], axis=1)
    with np.errstate(invalid="ignore"):
        f1_sample = hits[draws].sum(1) / den[draws].sum(1)
    return dict(timing_corr=timing_sample, pause_f1=f1_sample)


def _paired(seed_rows, model_metrics):
    """Resample once per recording, carrying every trained seed together."""
    reference = seed_rows[0]["audio"]
    keys = ("recording_id", "speaker_id", "emotion", "frames", "true_active_fraction", "true_speed_m_s")
    draws = _draws(reference)
    boot, per_clip = {}, {}
    for name in MODELS:
        runs = [results[name] for results in seed_rows]
        for rows in runs:
            if len(rows) != len(reference) or any(a[k] != b[k] for a, b in zip(rows, reference) for k in keys):
                raise ValueError("Unmatched recording rows across models or runs")
        samples = [_bootstrap(rows, draws) for rows in runs]
        boot[name] = {k: np.mean([s[k] for s in samples], axis=0) for k in samples[0]}
        per_clip[name] = {k: np.mean(np.array([[r[k] for r in rows] for rows in runs], float), axis=0)
                          for k in DIRECTION}
    pairs = {}
    for a, b in PAIRS:
        entry = {}
        for k, direction in DIRECTION.items():
            diff = per_clip[a][k] - per_clip[b][k]
            valid = diff[np.isfinite(diff)]
            stats = dict(n=len(valid), wins=int((direction*valid > 0).sum()),
                         losses=int((direction*valid < 0).sum()), ties=int((valid == 0).sum()),
                         mean_paired_delta=float(valid.mean()) if len(valid) else None)
            if k in boot[a]:
                delta = boot[a][k] - boot[b][k]
                delta = delta[np.isfinite(delta)]
                left, right = model_metrics[a][k], model_metrics[b][k]
                stats["aggregate_delta"] = left-right if None not in (left, right) else None
                stats["valid_resamples"] = len(delta)
                stats["interval_95"] = np.percentile(delta, [2.5, 97.5]).tolist() if len(delta) else None
            entry[k] = stats
        pairs[f"{a}_minus_{b}"] = entry
    return pairs


def evaluate(seed, data, cache, predictions, output_dir):
    """Score frozen predictions. The caller supplies predictions on the matched test split only."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    folder, prior, ref = _check_cohort(seed, data, cache)
    target = data["motion"].reshape(-1, len(JOINTS), 6)
    if not np.isfinite(target).all() or set(MODELS + SWAPS) - predictions.keys():
        raise ValueError("Missing reference motion or control predictions")
    report = {k: prior[k] for k in ("manifest", "condition_sha256", "speakers", "recordings", "label_counts")}
    labels = cache["labels"]
    permutation = shuffle_indices(data["speakers"])
    report.update(seed=seed, protocol=PROTOCOL, split="test", models={}, metrics={},
                  shuffle=dict(seed=2026, changed_labels=int((labels != labels[permutation]).sum()),
                               protocol="One different recording of the same speaker supplies the vector."))
    details = {}
    for name in MODELS:
        scores = _measure(predictions[name], target, ref, data, labels)
        details[name] = scores.pop("per_recording")
        if name in BASELINES:
            saved = BASELINES[name]
            old = _read(folder / f"test/{saved}_metrics.json")
            _check_baseline(details[name], old["per_recording"])
            scores["baseline_verified"] = prior["models"][saved]["checkpoint"]
        report["models"][name] = scores
        brief = report["metrics"][name] = _metrics(scores)
        print(seed, name, {k: round(brief[k], 5) if brief[k] is not None else None
              for k in ("timing_corr", "pause_f1", "pause_recall", "wrist_error_mm", "spread_mm")}, flush=True)
    report["same_audio"] = motion.swaps({k: predictions[k] for k in SWAPS},
                                        data["lengths"], data["speakers"], data["recordings"])
    report["paired"] = _paired([details], report["metrics"])
    write(output_dir / "per_recording.json", details)
    report["details_sha256"] = file_hash(output_dir / "per_recording.json")
    write(output_dir / "summary.json", report)
    return report


def _avg(items):
    if isinstance(items[0], dict):
        if any(d.keys() != items[0].keys() for d in items):
            raise ValueError("Mismatched keys across runs")
        return {k: _avg([x[k] for x in items]) for k in items[0]}
    return float(np.mean(items)) if None not in items else None


def main():
    reports, details = [], []
    for seed in SEEDS:
        path = OUT / str(seed) / "test"
        report = _read(path / "summary.json")
        if (report["seed"] != seed or report["split"] != "test"
                or report["details_sha256"] != file_hash(path / "per_recording.json")):
            raise ValueError(f"Invalid matched evaluation for {seed}")
        details.append(_read(path / "per_recording.json"))
        reports.append(report)
    keys = ("manifest", "condition_sha256", "speakers", "recordings", "label_counts", "shuffle", "protocol")
    if any(reports[0][k] != reports[1][k] for k in keys):
        raise ValueError("Inconsistent evaluation cohorts or protocols")
    result = {k: reports[0][k] for k in keys}
    result.update(seeds=list(SEEDS), aggregation="Average reported scores across seeds. "
                  "Average per-recording scores across seeds before counting wins. "
                  "Resample each recording together with both seeds for percentile intervals.",
                  models=_avg([r["metrics"] for r in reports]),
                  same_audio=_avg([r["same_audio"]["pairs"] for r in reports]),
                  per_seed={str(r["seed"]): r["metrics"] for r in reports})
    result["paired"] = _paired(details, result["models"])
    result["by_speaker"] = {}
    for speaker in result["speakers"]:
        records = {}
        for name in MODELS:
            groups = [r["models"][name]["by_speaker"][speaker] for r in reports]
            records[name] = _avg([dict(timing_corr=s["timing_corr"], wrist_error_mm=s["wrist_error_mm"],
                                       pause_f1=s["pooled"]["pause_f1"], pause_recall=s["pooled"]["pause_recall"])
                                  for s in groups])
        result["by_speaker"][speaker] = records
    result["sadness_minus_neutral"] = {
        name: _avg([r["models"][name]["vs_neutral"]["by_emotion"]["sadness"] for r in reports])
        for name in MODELS}
    write(OUT / "comparison.json", result)
    print(json.dumps(result["models"], indent=2))
    return result


if __name__ == "__main__":
    main()
