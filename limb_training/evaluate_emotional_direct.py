"""Paired held-out comparison of three frozen Direct variants and condition swaps."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from limb_training import emotion_motion_eval, speech_metrics
from limb_training.config import file_hash
from limb_training.evaluate_activity import active_labels, add_counts
from limb_training.speech_pairs import JOINTS
from limb_training.train_audio_condition import EMOTIONS
from limb_training.train_direct_speech import read_pairs
from limb_training.train_emotional_direct import (
    DEFAULT_DIR, MODES, ROOT, conditions, load, matched, predict, vectors,
)


def shuffle_indices(speakers, seed=2026):
    """One fixed within-speaker derangement, preserving each speaker's label histogram."""
    out = np.arange(len(speakers))
    rng = np.random.default_rng(seed)
    for speaker in np.unique(speakers):
        rows = rng.permutation(np.flatnonzero(speakers == speaker))
        if len(rows) < 2:
            raise ValueError("Need multiple recordings per speaker")
        out[rows] = np.roll(rows, 1)
    return out


def frozen(folder, directory):
    models, metadata = {}, {}
    for mode in MODES:
        path = folder / mode / "best.pt"
        history = json.loads(path.with_name("history.json").read_text())
        net, ck = load(path, directory)
        cfg = ck["settings"]
        if (cfg["condition"] != mode or len(history) != cfg["epochs"]
                or ck["validation"] != max(history, key=lambda row: row["score"])):
            raise ValueError(f"Incomplete training or non-validation checkpoint for {mode}")
        if models:
            other = models["audio"][1]
            if (any(not torch.equal(ck[f], other[f]) for f in ("xm", "xs", "ym", "ys"))
                    or any(cfg[k] != v for k, v in other["settings"].items() if k != "condition")):
                raise ValueError("Inconsistent training or normalization")
        models[mode] = (net, ck)
        metadata[mode] = {"checkpoint": file_hash(path), "epoch": ck["validation"]["epoch"],
                          "validation": ck["validation"], "settings": cfg,
                          "train_seconds": sum(row["seconds"] for row in history)}
    return models, metadata


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def compare(folder=ROOT, directory=DEFAULT_DIR, split="test"):
    torch.set_num_threads(4)
    models, metadata = frozen(folder, directory)
    inputs = conditions(split, directory)
    training = conditions("train", directory)
    data = matched(read_pairs(split), inputs)
    if set(training["speakers"]) & set(data["speakers"]):
        raise ValueError("Training speakers in evaluation set")
    lengths, speakers, rec = [data[k] for k in ("lengths", "speakers", "recordings")]
    seqs = np.split(data["speech"], np.cumsum(lengths)[:-1])
    labels = inputs["labels"]
    perm = shuffle_indices(speakers)
    path = folder / split
    path.mkdir(exist_ok=True)
    predictions = {}
    actual = data["motion"].reshape(-1, len(JOINTS), 6)
    ref = models["audio"][1]["ym"].numpy().reshape(-1, 6)
    truth = active_labels(actual, lengths)
    report = {
        "split": split, "models": metadata, "manifest": str(data["manifest"]),
        "condition_sha256": file_hash(directory / f"{split}.npz"),
        "recordings": len(rec), "speakers": np.unique(speakers).tolist(),
        "label_counts": dict(zip(EMOTIONS, np.bincount(labels, minlength=8).tolist())),
        "shuffle": {"seed": 2026, "changed_labels": int(np.sum(labels != labels[perm])),
                    "protocol": "Replace condition with a different recording from the same speaker. "
                                "The replacement can share the original emotion."},
        "scope": "Held-out speakers, prompts may recur. No retrieval. Fixed root and stance. "
                 "One frozen clip-level embedding per recording. Oracle uses test annotations by design.",
    }
    def generate(mode, codes):
        if len(seqs) != len(codes):
            raise ValueError("One condition per recording required")
        return np.concatenate([predict(*models[mode], x, c) for x, c in zip(seqs, codes)])

    for mode in MODES:
        codes = vectors(mode, inputs)
        predictions[mode] = generate(mode, codes)
        current = predictions[mode].reshape(actual.shape)
        metrics = speech_metrics.evaluate(current, actual, ref, lengths, speakers, rec)
        add_counts(metrics, active_labels(current, lengths), truth)
        metadata[mode]["summary"] = metrics["summary"]
        metadata[mode]["by_speaker"] = metrics["by_speaker"]
        write(path / f"{mode}_metrics.json", metrics)
        print(mode, "timing", metrics["summary"]["timing_corr"],
              "pause F1", metrics["summary"]["pooled"]["pause_f1"], flush=True)
        if mode != "audio":
            predictions[mode + "_shuffled"] = generate(mode, codes[perm])
    grouped = emotion_motion_eval.evaluate(data, labels, predictions)
    for mode in MODES:
        metadata[mode]["macro"] = grouped["models"][mode]["macro"]
        metadata[mode]["vs_neutral"] = grouped["models"][mode]["vs_neutral"]
    report["paired"] = grouped["comparisons"]
    write(path / "emotion_metrics.json", grouped)
    del predictions
    # Three diagnostic, controlled style settings. No test embeddings enter the centroids.
    report["same_audio"] = {}
    for mode in ("oracle", "embedding"):
        train_vectors = vectors(mode, training)
        examples = {}
        for emotion in ("neutral", "happiness", "sadness"):
            group = training["labels"] == EMOTIONS.index(emotion)
            center = train_vectors[group].mean(0)
            examples[emotion] = generate(mode, np.broadcast_to(center, (len(seqs), len(center))))
        report["same_audio"][mode] = emotion_motion_eval.swaps(examples, lengths, speakers, rec)
        report["same_audio"][mode]["input"] = "Training class centroids" if mode == "embedding" else "One-hot labels"
        del examples
    write(path / "comparison.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--conditions", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    args = parser.parse_args()
    compare(args.run_dir, args.conditions, args.split)
