"""Reproduce the frozen speaker and emotion diagnostics on the BEAT test split.

Run with the emo-anim environment from the repository root:
    python -B reports/revised_20261214/work/audit_mlp.py

Only audit_mlp.json is written. The checkpoint and the original reports are read-only.
"""

from collections import Counter, defaultdict
from itertools import combinations_with_replacement
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from limb_training import train_audio_condition as audio

RUN = ROOT / "runs/limb_audio_20261212"


def nearest_matches(similarities, labels):
    # The diagonal is already excluded, so even the baseline has N-1 options.
    neighbor = similarities.argmax(axis=1)
    matches = int(np.count_nonzero(labels[neighbor] == labels))
    n = len(labels)
    random_matches = sum(k * (k - 1) for k in Counter(labels).values())
    return {
        "count": matches,
        "proportion": matches / n,
        "uniform_other_recording_probability": random_matches / (n * (n - 1)),
    }


def cell_comparison(similarities, speakers, emotions):
    groups = {
        (speaker, emotion): np.flatnonzero((speakers == speaker) & (emotions == emotion))
        for speaker in sorted(set(speakers)) for emotion in range(len(audio.EMOTIONS))
    }
    if any(len(rows) < 2 for rows in groups.values()):
        raise ValueError("Within-cell estimates require at least two recordings per cell")
    scores = defaultdict(list)
    for a, b in combinations_with_replacement(groups, 2):
        block = similarities[np.ix_(groups[a], groups[b])]
        if a == b:
            block = block[np.triu_indices(len(block), k=1)]
        key = "same_speaker" if a[0] == b[0] else "different_speaker"
        key += "_same_emotion" if a[1] == b[1] else "_different_emotion"
        scores[key].append(float(block.mean()))
    return {
        "method": "Average pairwise cosines within each unordered pair of speaker-emotion cells, "
                  "excluding self, then average cell-pair means with equal weight within category.",
        "cell_count": len(groups),
        "cell_sizes": {
            str(s): {audio.EMOTIONS[i]: len(rows) for (t, i), rows in groups.items() if s == t}
            for s in sorted(set(speakers))
        },
        "comparisons": {
            k: {"cell_pair_count": len(values), "mean_cosine": float(np.mean(values))}
            for k, values in scores.items()
        },
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    reference = json.loads((RUN / "test.json").read_text(encoding="utf-8"))
    validation = json.loads((RUN / "validation.json").read_text(encoding="utf-8"))
    digest = audio.file_hash(RUN / audio.MODEL_NAME)
    if digest != validation["checkpoint_sha256"] or digest != reference["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint differs from the original evaluation")
    model, payload = audio.load_model(RUN / audio.MODEL_NAME)
    splits, manifests = audio.verified_splits()
    if manifests != payload["manifest_sha256"]:
        raise ValueError("Manifest provenance mismatch")
    x, y, names, clip_digest = audio.extract_split(splits["test"], "test")
    original = reference["predictions"]
    if clip_digest != reference["sampled_audio_sha256"] or names != [r["recording_id"] for r in original]:
        raise ValueError("Sampled clips or recording order differ from the frozen test")
    np.testing.assert_array_equal(y, [r["emotion_id"] for r in original])
    speakers = np.array([r["speaker_id"] for r in splits["test"]])
    values = ((torch.from_numpy(x) - payload["mean"]) / payload["scale"]).clamp(-8, 8)
    hidden = model[:5](values)
    probabilities = model[5:](hidden).softmax(-1)
    estimates = probabilities.mean(dim=1).numpy()
    np.testing.assert_allclose(estimates, [r["probabilities"] for r in original], rtol=1e-5, atol=1e-7)
    prediction = estimates.argmax(axis=1)
    if audio.metrics(y, prediction) != reference["test"]:
        raise ValueError("Recomputed metrics differ from the frozen test")

    # Diagnostic only. The classifier itself averages probabilities, not hidden states.
    pooled = hidden.mean(dim=1).double().numpy()
    pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
    cosine = pooled @ pooled.T
    np.fill_diagonal(cosine, -np.inf)
    distinct = Counter(len(set(row)) for row in probabilities.argmax(-1).numpy())
    output = {
        "run": RUN.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": digest,
        "sampled_audio_sha256": clip_digest,
        "selected_epoch": payload["selected_epoch"],
        "recordings": len(names),
        "clips_per_recording": x.shape[1],
        "verified_original_test_predictions": True,
        "scope": "Descriptive analysis of held-out recordings only. No model fitting or selection.",
        "representation": "Mean post-second-GELU vector over clips, then L2 normalization per recording.",
        "dimension": pooled.shape[1],
        "nearest_neighbor": {
            "method": "Maximum cosine over other test recordings. Uniform baseline = sum n_g(n_g-1) / N(N-1).",
            "same_speaker": nearest_matches(cosine, speakers),
            "same_emotion": nearest_matches(cosine, y),
        },
        "speaker_emotion_cells": cell_comparison(cosine, speakers, y),
        "clip_top1_agreement": {
            "all_three_agree": distinct[1],
            "two_agree": distinct[2],
            "all_three_different": distinct[3],
            "all_three_agree_proportion": distinct[1] / len(y),
        },
        "class_order": list(audio.EMOTIONS),
        "speaker_breakdown": {},
    }
    for speaker in sorted(set(speakers)):
        mask = speakers == speaker
        output["speaker_breakdown"][str(speaker)] = {
            "recordings": int(mask.sum()),
            "correct": int(np.count_nonzero(prediction[mask] == y[mask])),
            "confusion_actual_by_predicted": audio.metrics(y[mask], prediction[mask])["confusion_actual_by_predicted"],
        }
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
