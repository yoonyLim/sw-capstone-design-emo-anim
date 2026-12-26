"""Verify and evaluate the 24 paired separated and five-part Unity exports.

Run python -m limb_training.check_limb_unity --prepare before the Unity export.
Run without arguments after Unity writes <index>.separated.bin and <index>.limb.bin.
"""
import argparse
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from limb_training import limb_specific
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.emotion_motion_eval import _wrists
from limb_training.eval_limb_specific import _arms
from limb_training.evaluate_emotional_direct import write
from limb_training.evaluate_separated import _measure, _metrics
from limb_training.separated import OUT as SEPARATED, branches, synthesize
from limb_training.speech_metrics import FPS, SMOOTH_SECONDS
from limb_training.speech_pairs import JOINTS
from limb_training.train_direct_speech import read_pairs
from limb_training.train_emotional_direct import conditions, matched, vectors
from limb_training.unity_motion_eval import (
    differences, faded_prediction, manifest_text, panel, read_playback, source_quats,
)


HERE = limb_specific.ROOT / "unity/panel"
RIG = PROJECT_ROOT / "unity/EmoAnimLab/Assets/Resources/paired_audio.bytes"
SEED = 2026
SADNESS = "6/6_carla_0_81_81"


def read_rest(path):
    with path.open("rb") as stream:
        if stream.read(4) != b"DSP2" or np.fromfile(stream, "<i4", 3).tolist() != [7, 16, 12]:
            raise ValueError("Unexpected paired rig")
        if np.fromfile(stream, "<i4", 16).tolist() != JOINTS:
            raise ValueError("Unexpected upper-body joint order")
        return source_quats(np.fromfile(stream, "<f4", 75 * 4).reshape(75, 4)[JOINTS])


def sadness_speed(poses):
    """Smoothed mean of the two wrist speeds on [38,40) s in the entire Sadness take."""
    xyz = _wrists(poses, len(poses))
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=-1).mean(axis=1) * FPS
    filtered = gaussian_filter1d(speed, SMOOTH_SECONDS * FPS)
    # The velocity at each bin boundary uses the two adjacent pose samples.
    t = (np.arange(len(speed)) + 1) / FPS
    window = (t >= 38) & (t < 40)
    if window.sum() != 2 * FPS:
        raise ValueError("Incomplete Sadness interval")
    return float(filtered[window].mean())


@torch.inference_mode()
def score(rows):
    manifest = HERE / "inputs.tsv"
    if manifest.read_bytes() != manifest_text(rows).encode("ascii"):
        raise ValueError("Unexpected panel membership or ordering")
    cache = conditions("test")
    data = matched(read_pairs("test"), cache)
    indices = [r["condition_index"] for r in rows]
    subset = {k: data[k][indices] for k in ("lengths", "recordings", "speakers")}
    if subset["recordings"].tolist() != [r["recording"] for r in rows]:
        raise ValueError("Wrong playback order")
    frames = [int(round(60 * r["duration"])) for r in rows]
    if not np.array_equal(frames, 4 * subset["lengths"]) or np.any(cache["starts"][indices]):
        raise ValueError("Expected complete recordings")
    bounds = np.r_[0, data["lengths"].cumsum()]
    regions = [slice(bounds[i], bounds[i+1]) for i in indices]
    inputs = [data["speech"][s] for s in regions]
    recorded = [data["motion"][s].reshape(-1, len(JOINTS), 6) for s in regions]
    target = np.concatenate(recorded)
    arm_truth = _arms(target, subset["lengths"])
    labels = cache["labels"][indices]
    codes = vectors("embedding", cache)[indices]
    models = limb_specific.load(SEED)
    prior, controller = models[2:4]
    reference = prior[1]["ym"].numpy().reshape(len(JOINTS), 6)
    rest = read_rest(RIG)
    k = subset["recordings"].tolist().index(SADNESS)
    report = dict(
        manifest_sha256=file_hash(manifest), rig_sha256=file_hash(RIG),
        checkpoints=dict(separated=file_hash(SEPARATED / str(SEED) / "separated.pt"),
                         limb=file_hash(limb_specific.ROOT / str(SEED) / "limb.pt")),
        recordings=len(rows), seed=SEED, seconds=sum(frames) / 60, frames_15hz=len(target),
        models={}, parity={}, sadness_38_to_40_s={"recorded": sadness_speed(recorded[k])},
        selection="First scripted test WAV per speaker and emotion in filename order.",
        protocol="Paired 16-joint Unity playback at frames 2, 6, 10, ... with identical speech and "
                 "loop fades in Python. Timing and position are per-recording medians. Pause F1 "
                 "pools within-recording intervals. Arm speeds and spread are equal-recording means. "
                 "Wins count recordings where limb exceeds separated, excluding ties and missing values. "
                 "The Sadness interval uses mean bilateral smoothed speed in m/s for 6/6_carla_0_81_81.",
    )
    details = {}
    for name in ("separated", "limb"):
        tracks, expected = [], []
        for i, (n, x, code) in enumerate(zip(frames, inputs, codes)):
            tracks.append(read_playback(HERE / f"{i}.{name}.bin", n, 1)[0])
            raw = (synthesize(*branches(prior, x), code, controller) if name == "separated"
                   else limb_specific.predict(models, x, code))
            expected.append(faded_prediction(x, raw, rest))
        actual = np.concatenate(tracks)
        error = differences(actual, np.concatenate(expected))
        if not np.isfinite(error["max_deg"]) or error["max_deg"] > .05:
            raise ValueError(f"Parity failed for {name} {error}")
        report["parity"][name] = error
        scores = _measure(actual, target, reference, subset, labels)
        details[name] = scores["per_recording"]
        summary = report["models"][name] = _metrics(scores)
        arm_pred = _arms(actual, subset["lengths"])
        for row, pred, truth in zip(details[name], arm_pred, arm_truth):
            row.update(pred)
            row.update({"true_" + key: value for key, value in truth.items()})
        for key in arm_truth[0]:
            for prefix in ("", "true_"):
                field = prefix + key
                summary[field] = float(np.mean([row[field] for row in details[name]]))
        report["sadness_38_to_40_s"][name] = sadness_speed(tracks[k])
    report["wins"] = {
        metric: sum(b[metric] > a[metric] for a, b in zip(details["separated"], details["limb"])
                    if None not in (a[metric], b[metric]))
        for metric in ("timing_corr", "pause_f1")
    }
    write(HERE / "per_recording.json", details)
    report["details_sha256"] = file_hash(HERE / "per_recording.json")
    write(HERE / "summary.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = panel()
    if args.prepare:
        HERE.mkdir(parents=True, exist_ok=True)
        manifest = HERE / "inputs.tsv"
        manifest.write_bytes(manifest_text(rows).encode("ascii"))
        print(manifest, len(rows), "recordings")
    else:
        score(rows)


if __name__ == "__main__":
    main()
