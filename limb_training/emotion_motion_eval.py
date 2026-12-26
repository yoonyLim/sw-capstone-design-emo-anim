"""Recording-level motion proxies for the Direct emotion-conditioning experiment.

Use unstandardized 6D upper-body rotations in speech_pairs order. The recording
label groups observations for scoring. No motion classifier is fitted here.
"""

from itertools import combinations
import re

import numpy as np
import torch

from limb_training.compare_speech_models import RESAMPLES, SEED
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.speech_metrics import ACTIVE_SPEED, FPS, _activity, _positions, _rig
from limb_training.speech_pairs import JOINTS
from limb_training.train_audio_condition import EMOTIONS


_SCORES = ("speed_mae_m_s", "spread_mae_mm", "activity_mae", "timing_corr")
_MEANS = (*_SCORES, "speed_m_s", "true_speed_m_s", "spread_mm", "true_spread_mm",
          "active_fraction", "true_active_fraction")


def _sequences(lengths, speakers, recordings):
    lengths = np.asarray(lengths)
    if (lengths.ndim != 1 or not len(lengths) or lengths.dtype.kind not in "iu" or lengths.min() < 2
            or len(speakers) != len(lengths) or len(recordings) != len(lengths)
            or len(set(map(str, recordings))) != len(lengths)):
        raise ValueError("Expected unique recordings, one speaker and at least two frames per recording")
    stops = np.cumsum(lengths)
    return [slice(int(end - n), int(end)) for n, end in zip(lengths, stops)]


@torch.inference_mode()
def _wrists(poses, count):
    poses = np.asarray(poses)
    if (poses.shape not in ((count, len(JOINTS) * 6), (count, len(JOINTS), 6))
            or not np.isfinite(poses).all()):
        raise ValueError("Expected finite upper-body rotations covering exactly the requested frames")
    rig = _rig()
    result = np.empty((count, 2, 3), dtype=np.float64)
    for start in range(0, count, 8192):
        sl = slice(start, start + 8192)
        x = torch.tensor(poses[sl], dtype=torch.float64).reshape(-1, len(JOINTS), 6)
        result[sl] = _positions(rotation_6d_to_matrix(x), *rig).numpy()
    return result


def _spread(wrists):
    # Static offsets from body shape or a fixed raised arm should not count as movement.
    centered = wrists - wrists.mean(axis=0)
    radius_sq = np.square(centered).sum(axis=-1).mean(axis=0)
    return float(np.sqrt(radius_sq).mean() * 1000)


def _recording(predicted, actual):
    act = _activity(np.stack((predicted, actual), axis=1))
    spread, truth = _spread(predicted), _spread(actual)
    return {
        "speed_m_s": act["speed_m_s"], "true_speed_m_s": act["true_speed_m_s"],
        "spread_mm": spread, "true_spread_mm": truth,
        "active_fraction": act["active_fraction"], "true_active_fraction": act["true_active_fraction"],
        "speed_mae_m_s": abs(act["speed_m_s"] - act["true_speed_m_s"]),
        "spread_mae_mm": abs(spread - truth),
        "activity_mae": abs(act["active_fraction"] - act["true_active_fraction"]),
        "timing_corr": act["timing_corr"],
    }


def _means(rows):
    result = {}
    for key in _MEANS:
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def _summarize(rows):
    by_emotion = {}
    for emotion in EMOTIONS:
        group = [row for row in rows if row["emotion"] == emotion]
        if group:
            by_emotion[emotion] = {
                "recordings": len(group),
                "speakers": len({row["speaker_id"] for row in group}),
                "valid_timing": sum(row["timing_corr"] is not None for row in group),
                **_means(group),
            }
    macro = _means(list(by_emotion.values()))
    macro["classes"] = len(by_emotion)
    macro["timing_classes"] = sum(group["valid_timing"] > 0 for group in by_emotion.values())
    return {"macro": macro, "by_emotion": by_emotion}


def _vs_neutral(rows):
    """Compare each speaker's scripted, non-neutral means with their scripted Neutral mean."""
    # The conversation subset of BEAT is neutral only. Exclude it specifically
    # for this contrast, keeping the main matched evaluation cohort intact.
    scripted = [row for row in rows if re.search(r"_0_\d+_\d+$", row["recording_id"])]
    grouped = {}
    for speaker in sorted({row["speaker_id"] for row in scripted}):
        groups = _summarize([r for r in scripted if r["speaker_id"] == speaker])["by_emotion"]
        if "neutral" not in groups:
            continue
        for emotion, values in groups.items():
            if emotion == "neutral":
                continue
            result = {}
            for metric in ("speed_m_s", "spread_mm", "active_fraction"):
                for key in (metric, "true_" + metric):
                    result[key] = values[key] - groups["neutral"][key]
                result["error_" + metric] = abs(result[metric] - result["true_" + metric])
            grouped.setdefault(emotion, {})[speaker] = result

    def average(items):
        return {key: float(np.mean([row[key] for row in items])) for key in items[0]} if items else {}

    contrasts = {name: average(list(items.values())) for name, items in grouped.items()}
    return {
        "scripted_recordings": len(scripted), "macro": average(list(contrasts.values())),
        "by_emotion": contrasts, "by_emotion_and_speaker": grouped,
    }


def _paired(left, right):
    """Macro change, resampling recording pairs within each speaker and emotion."""
    summary = {}
    for metric in _SCORES:
        groups = {}
        for a, b in zip(left, right):
            if a[metric] is None or b[metric] is None:
                continue
            key = (a["emotion"], a["speaker_id"])
            groups.setdefault(key, []).append(a[metric] - b[metric])
        if not groups:
            summary[metric] = {"delta": None, "interval_95": None, "recordings": 0, "classes": 0}
            continue
        rng = np.random.default_rng(SEED)
        sizes = {}
        for (emotion, _), vals in groups.items():
            sizes[emotion] = sizes.get(emotion, 0) + len(vals)
        change = 0.0
        samples = np.zeros(RESAMPLES)
        for (emotion, _), vals in groups.items():
            denom = sizes[emotion] * len(sizes)
            change += sum(vals) / denom
            samples += rng.choice(vals, size=(RESAMPLES, len(vals))).sum(axis=1) / denom
        summary[metric] = {
            "delta": float(change), "interval_95": np.percentile(samples, [2.5, 97.5]).tolist(),
            "recordings": sum(sizes.values()), "classes": len(sizes),
        }
    return summary


def evaluate(data, labels, predictions):
    """Evaluate matched raw rotations for each model, using BEAT emotion IDs 0 to 7 as labels."""
    speakers, recordings = data["speakers"], data["recordings"]
    seqs = _sequences(data["lengths"], speakers, recordings)
    labels = np.asarray(labels)
    if (labels.shape != (len(seqs),) or labels.dtype.kind not in "iu" or labels.min() < 0
            or labels.max() >= len(EMOTIONS) or not predictions):
        raise ValueError("Expected one BEAT emotion ID per recording and at least one model")
    actual = _wrists(data["motion"], seqs[-1].stop)
    models = {}
    for name, poses in predictions.items():
        predicted = _wrists(poses, len(actual))
        rows = [{
            "recording_id": str(recordings[i]), "speaker_id": str(speakers[i]),
            "emotion": EMOTIONS[labels[i]], **_recording(predicted[sl], actual[sl]),
        } for i, sl in enumerate(seqs)]
        score = _summarize(rows)
        score["by_speaker"] = {
            speaker: _summarize([r for r in rows if r["speaker_id"] == speaker])
            for speaker in sorted(set(map(str, speakers)))
        }
        score["vs_neutral"] = _vs_neutral(rows)
        score["per_recording"] = rows
        models[name] = score
    comparisons = {}
    for a, b in (("oracle", "audio"), ("embedding", "audio"), ("embedding", "oracle"),
                 ("oracle", "oracle_shuffled"), ("embedding", "embedding_shuffled")):
        if a in models and b in models:
            comparisons[f"{a}_minus_{b}"] = _paired(models[a]["per_recording"], models[b]["per_recording"])
    return {
        "models": models, "comparisons": comparisons,
        "protocol": {
            "units": f"Root-relative wrist positions on the fixed BEAT rig at {FPS} Hz. "
                     f"Activity is the fraction of steps with mean bilateral speed above {ACTIVE_SPEED} m/s.",
            "spread_mm": "RMS distance from each wrist's own temporal centroid, averaged over the two wrists.",
            "scores": "Absolute error in each recording's mean speed, spread and active fraction. "
                      "Timing is the speech_metrics smoothed wrist-speed correlation.",
            "macro": "Average recordings within each observed emotion, then average emotions equally. "
                     "Undefined timing correlations are omitted. Each evaluated segment has a recording label.",
            "vs_neutral": "Scripted recordings only. For each speaker subtract their neutral recording mean "
                          "from each other emotion mean. Error is absolute generated minus recorded contrast. "
                          "Average speakers equally, then emotions equally. Prompts can differ across emotions.",
            "comparisons": f"First model minus second on valid pairs. Percentile intervals using {RESAMPLES} "
                           f"paired resamples within speaker and emotion, seed {SEED}. These intervals hold "
                           "speakers, training runs and any condition permutations fixed.",
            "scope": "Measures motion agreement with the recorded take. Emotional recognizability requires "
                     "separate perceptual evaluation.",
        },
    }


def swaps(predictions, lengths, speakers, recordings):
    """Measure motion changes for different conditions supplied on identical speech inputs."""
    seqs = _sequences(lengths, speakers, recordings)
    if len(predictions) < 2:
        raise ValueError("Need at least two conditions on the same audio")
    positions = {key: _wrists(poses, seqs[-1].stop) for key, poses in predictions.items()}
    def movement(wrists):
        speed = np.linalg.norm(np.diff(wrists, axis=0), axis=-1).mean() * FPS
        return [speed, _spread(wrists)]

    measures = {key: np.array([movement(data[sl]) for sl in seqs]) for key, data in positions.items()}
    pairs = {}
    for a, b in combinations(positions, 2):
        values = measures[b] - measures[a]
        displacement = [np.linalg.norm(positions[b][sl] - positions[a][sl], axis=-1).mean() * 1000
                        for sl in seqs]
        pairs[f"{b}_minus_{a}"] = {
            "speed_delta_m_s": float(values[:, 0].mean()),
            "spread_delta_mm": float(values[:, 1].mean()),
            "wrist_displacement_mm": float(np.mean(displacement)),
            "faster_recordings": int((values[:, 0] > 0).sum()),
            "larger_spread_recordings": int((values[:, 1] > 0).sum()),
        }
    return {
        "recordings": len(seqs), "speakers": len(set(map(str, speakers))), "pairs": pairs,
        "protocol": "Only the condition changes. Equal recording weights. Signed speed and spread changes "
                    "follow the order in each pair name. Wrist displacement is the mean unsigned distance "
                    "between the two generated trajectories. This measures sensitivity to the condition.",
    }
