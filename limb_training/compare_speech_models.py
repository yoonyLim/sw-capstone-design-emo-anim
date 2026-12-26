"""Compare direct and latent speech models on paired, speaker-held-out recordings."""

import argparse
import json
from pathlib import Path

import numpy as np


MODELS = ("direct", "latent")
RESAMPLES = 5000
SEED = 2026
# A sign of zero denotes a descriptive value with no preferred direction.
METRICS = {
    "timing_corr": ("Wrist speed correlation", 1),
    "shifted_audio_corr": ("Correlation with shifted audio", 0),
    "timing_gain": ("Correlation gain over shifted audio", 1),
    "wrist_error_mm": ("Wrist position error (mm)", -1),
    "angle_deg": ("Joint angle error (degrees)", -1),
    "speed_ratio": ("Speed ratio to recorded motion", 0),
    "speed_error": ("Absolute speed ratio error from 1", -1),
    "active_fraction": ("Fraction of time active", 0),
    "activity_error": ("Absolute active fraction error", -1),
}


def paired_data(direct, latent):
    """Match by recording ID and confirm the reference motion and protocol agree."""
    for key in ("split", "manifest"):
        if not direct[key] or direct[key] != latent[key]:
            raise ValueError(f"Different or missing {key}")
    for key in ("train_manifest", "validation_manifest", "features", "joints", "fps"):
        if not direct["settings"][key] or direct["settings"][key] != latent["settings"][key]:
            raise ValueError(f"Different or missing {key}")
    training = set(map(str, direct["settings"]["train_speakers"]))
    if training != set(map(str, latent["settings"]["train_speakers"])):
        raise ValueError("Training speakers differ")
    protocol = direct["aligned"]["protocol"]
    tables = []
    for report in (direct, latent):
        for condition in ("aligned", "shifted_audio"):
            result = report[condition]
            rows = result["per_recording"]
            table = {row["recording_id"]: row for row in rows}
            if not rows or len(table) != len(rows):
                raise ValueError("Empty or duplicated recordings")
            if result["protocol"] != protocol or (tables and table.keys() != tables[0].keys()):
                raise ValueError("Evaluation protocols or recording IDs differ")
            tables.append(table)
    ids = sorted(tables[0])
    speakers = np.array([str(tables[0][key]["speaker_id"]) for key in ids])
    if training.intersection(speakers):
        raise ValueError("Training and evaluation speakers overlap")
    for rid in ids:
        for table in tables[1:]:
            for key in ("speaker_id", "frames"):
                if tables[0][rid][key] != table[rid][key]:
                    raise ValueError(f"Different {key} for {rid}")

    def column(name):
        return np.array([[table[rid][name] for table in tables] for rid in ids], dtype=float)

    reference = {}
    for key in ("baseline_wrist_error_mm", "baseline_angle_deg", "true_speed_m_s", "true_active_fraction"):
        values = column(key)
        if not np.isfinite(values).all() or not np.allclose(values, values[:, :1], atol=1e-6):
            raise ValueError(f"Different or invalid target values for {key}")
        reference[key] = float(np.median(values[:, 0]))
    pairs = {key: column(key)[:, ::2] for key in ("angle_deg", "wrist_error_mm", "speed_ratio", "active_fraction")}
    # Use the repeated inference with shifted audio input. The evaluator's shifted_corr
    # field instead rolls an already generated wrist-speed trace and answers a different question.
    timing = column("timing_corr")
    timing[~np.isfinite(timing).all(axis=1)] = np.nan
    pairs["timing_corr"] = timing[:, ::2]
    pairs["shifted_audio_corr"] = timing[:, 1::2]
    pairs["timing_gain"] = pairs["timing_corr"] - pairs["shifted_audio_corr"]
    pairs["speed_error"] = np.abs(pairs["speed_ratio"] - 1)
    pairs["activity_error"] = np.abs(pairs["active_fraction"] - column("true_active_fraction")[:, ::2])
    return speakers, pairs, reference


def interval(delta, speakers):
    """Resample paired recordings within each speaker, keeping speaker counts fixed."""
    rng = np.random.default_rng(SEED)
    samples = np.empty((RESAMPLES, len(delta)))
    for speaker in np.unique(speakers):
        mask = speakers == speaker
        samples[:, mask] = rng.choice(delta[mask], size=(RESAMPLES, int(mask.sum())))
    return np.percentile(np.median(samples, axis=1), [2.5, 97.5]).tolist()


def summarize(speakers, pairs, bootstrap=False):
    result = {"recordings": len(speakers)}
    for key, (_, direction) in METRICS.items():
        valid = np.isfinite(pairs[key]).all(axis=1)
        if not valid.any():
            raise ValueError(f"No paired observations for {key}")
        values = pairs[key][valid]
        delta = values[:, 1] - values[:, 0]
        item = dict(zip(MODELS, np.median(values, axis=0).tolist()))
        item.update(n=len(delta), paired_delta=float(np.median(delta)))
        if bootstrap:
            item["paired_delta_95_interval"] = interval(delta, speakers[valid])
        if direction:
            item["latent_wins"] = int((direction * delta > 0).sum())
            item["direct_wins"] = int((direction * delta < 0).sum())
        if key == "timing_gain":
            item["aligned_audio_wins"] = dict(zip(MODELS, (values > 0).sum(axis=0).tolist()))
        result[key] = item
    return result


def compare(direct, latent):
    speakers, pairs, reference = paired_data(direct, latent)
    by_speaker = {}
    for speaker in np.unique(speakers):
        mask = speakers == speaker
        by_speaker[str(speaker)] = summarize(speakers[mask], {k: v[mask] for k, v in pairs.items()})
    return {
        "split": direct["split"], "manifest": direct["manifest"],
        "models": {model: {k: report[k] for k in ("checkpoint", "epoch", "settings", "method")}
                   for model, report in zip(MODELS, (direct, latent))},
        "reference": reference, "summary": summarize(speakers, pairs, bootstrap=True),
        "by_speaker": by_speaker,
        "uncertainty": {"method": "Paired percentile bootstrap by recording within each observed speaker",
                        "resamples": RESAMPLES, "seed": SEED, "confidence": 0.95},
    }


def markdown(report):
    summary, groups, ref = report["summary"], report["by_speaker"], report["reference"]
    gain = summary["timing_gain"]
    wins, n = gain["aligned_audio_wins"], gain["n"]
    lines = [
        "# Direct and latent speech motion models", "",
        "The direct model predicts joint rotations from speech. The latent model predicts motion codes "
        "that the five-part Autoencoder decodes into rotations.", "",
        f"The {report['split']} split includes {summary['recordings']} matched recordings from "
        f"{len(groups)} held-out speakers. Each recording has equal weight.", "",
        "## Paired results", "",
        "| Metric | Direct | Latent | Paired change | 95% interval | Latent wins |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, (label, direction) in METRICS.items():
        item = summary[key]
        low, high = item["paired_delta_95_interval"]
        count = f"{item['latent_wins']}/{item['n']}" if direction else "—"
        lines.append(f"| {label} | {item['direct']:.3f} | {item['latent']:.3f} | "
                     f"{item['paired_delta']:+.3f} | [{low:+.3f}, {high:+.3f}] | {count} |")
    lines += [
        "", "The model columns show medians. Paired change is the median of latent minus direct within "
        "each recording. Higher timing and lower errors count as wins. Ties count for neither model.", "",
        f"Using the original audio improved timing on {wins['direct']}/{n} recordings for the direct model "
        f"and {wins['latent']}/{n} for the latent model. The control reruns each model after shifting "
        "audio features by half the recording length. Timing requires valid correlations in all four runs.", "",
        f"The static training mean pose had {ref['baseline_wrist_error_mm']:.1f} mm wrist error and "
        f"{ref['baseline_angle_deg']:.2f} degrees joint error. Recorded wrists moved at a median "
        f"{ref['true_speed_m_s']:.3f} m/s and were active above 0.05 m/s for "
        f"{ref['true_active_fraction']:.1%} of intervals. A speed ratio of 1 matches recorded speed.", "",
        "## Results by speaker", "",
        "Each pair shows the direct value followed by the latent value.", "",
        "| Speaker | Recordings | Timing | Wrist error (mm) | Speed ratio |",
        "|---|---:|---:|---:|---:|",
    ]
    for speaker, group in groups.items():
        cells = [f"{group[key]['direct']:.3f} / {group[key]['latent']:.3f}"
                 for key in ("timing_corr", "wrist_error_mm", "speed_ratio")]
        lines.append(f"| {speaker} | {group['recordings']} | " + " | ".join(cells) + " |")
    lines += [
        "", f"The 95% intervals use {RESAMPLES:,} paired bootstrap resamples of recordings within each "
        "speaker, keeping speaker counts fixed. They describe variation among recordings for these speakers. "
        "The small speaker sample limits conclusions about new speakers and the intervals exclude training "
        "variability.", "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct_json", type=Path)
    parser.add_argument("latent_json", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    comparison = compare(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.direct_json, args.latent_json)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("comparison.json", json.dumps(comparison, indent=2, allow_nan=False)),
                       ("comparison.md", markdown(comparison))):
        path = args.output_dir / name
        path.write_text(data, encoding="utf-8")
        print(path)
