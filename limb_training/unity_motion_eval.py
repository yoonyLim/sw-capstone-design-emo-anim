"""Assess actual Unity playback on a fixed speaker-by-emotion panel.

Run python -m limb_training.unity_motion_eval --prepare before exporting poses
in Unity. Run without --prepare after Unity has written all 24 recordings.
Use --legacy to include the original Direct checkpoint and its *.legacy.bin exports.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from limb_training.config import PROJECT_ROOT

ROOT = PROJECT_ROOT / "runs/emotional_direct"
PANEL = ROOT / "unity/panel"


def panel():
    manifest = PROJECT_ROOT / "manifests/emotion_audit/emotion_ready/beat_test.jsonl"
    rows = {r["recording_id"]: r for r in map(json.loads, manifest.read_text(encoding="utf-8").splitlines())}
    with np.load(ROOT / "conditions/test.npz") as archive:
        cache = dict(archive)
    selected = []
    for speaker in sorted(set(cache["speakers"]), key=int):
        for label, emotion in enumerate(cache["class_order"]):
            eligible = [i for i, name in enumerate(cache["recordings"])
                        if cache["speakers"][i] == speaker and cache["labels"][i] == label
                        and re.search(r"_0_\d+_\d+$", name)]
            i = min(eligible, key=lambda j: cache["recordings"][j])
            row = rows[cache["recordings"][i]]
            path = Path(row["audio_path"]).resolve(strict=True)
            if row["emotion"] != emotion or row["speaker_id"] != speaker or cache["starts"][i] != 0:
                raise ValueError("Unexpected annotation or crop")
            selected.append(dict(index=len(selected), condition_index=i, emotion=str(emotion),
                                 recording=row["recording_id"], speaker=str(speaker), path=str(path),
                                 duration=row["audio_seconds"]))
    if len(selected) != 24 or len({r["recording"] for r in selected}) != 24:
        raise ValueError("Expected 24 distinct scripted test recordings")
    return selected


def manifest_text(rows):
    return "".join(f"{r['index']}\t{r['recording']}\t{r['path']}\n" for r in rows)


def source_quats(raw):
    """Undo Unity's Z reflection on xyzw quaternion vectors."""
    if not np.isfinite(raw).all() or np.max(abs(np.linalg.norm(raw, axis=-1) - 1)) > 0.001:
        raise ValueError("Expected finite unit quaternions")
    return raw.astype(np.float64) * [-1, -1, 1, 1]


def read_playback(path, frames, channels=2):
    from preprocessing.motion import quaternion_to_6d
    with path.open("rb") as handle:
        count = np.fromfile(handle, dtype="<i4", count=1)
        if count.tolist() != [frames]:
            raise ValueError(f"Unexpected frame count in {path}")
        quats = np.fromfile(handle, dtype="<f4").reshape(channels, frames, 16, 4)
    return quaternion_to_6d(source_quats(quats[:, 2::4]))


def faded_prediction(speech, motion, rest):
    """Replicate the silence and loop gains at each 15 Hz bin center."""
    import torch
    from scipy.ndimage import maximum_filter1d
    from scipy.spatial.transform import Rotation
    from limb_training.geometry import rotation_6d_to_matrix
    from preprocessing.motion import quaternion_to_6d
    def ease(y):
        x = np.clip(y, 0., 1.)
        return x*x*(3-2*x)
    activity = ease(maximum_filter1d(speech[:, 0], 13, mode="nearest") / .35)
    level = np.convolve(np.pad(activity, 4, mode="edge"), [1,2,3,4,5,4,3,2,1], "valid") / 25
    frame = np.arange(len(speech))*4 + 2
    gain = level * ease(np.minimum(frame, 4*len(speech)-1-frame) / 24.)
    base = Rotation.from_quat(np.tile(rest, (len(motion), 1)))
    local = rotation_6d_to_matrix(torch.tensor(motion, dtype=torch.float64)).numpy()
    change = (base.inv() * Rotation.from_matrix(local.reshape(-1, 3, 3))).as_rotvec()
    blended = base * Rotation.from_rotvec(change * gain.repeat(len(rest))[:, None])
    return quaternion_to_6d(blended.as_quat().reshape(len(motion), len(rest), 4))


def differences(first, second):
    import torch
    from scipy.spatial.transform import Rotation
    from limb_training.geometry import rotation_6d_to_matrix
    def rotations(x):
        mats = rotation_6d_to_matrix(torch.tensor(x, dtype=torch.float64)).numpy()
        return Rotation.from_matrix(mats.reshape(-1, 3, 3))
    deg = np.rad2deg((rotations(first).inv() * rotations(second)).magnitude())
    return {"mean_deg": float(deg.mean()), "p99_deg": float(np.percentile(deg, 99)),
            "max_deg": float(deg.max())}


def score(selected, legacy=False):
    import torch
    from limb_training import emotion_motion_eval, speech_metrics
    from limb_training.config import file_hash
    from limb_training.evaluate_activity import active_labels, add_counts
    from limb_training.speech_pairs import JOINTS
    from limb_training.train_direct_speech import read_pairs
    from limb_training.train_emotional_direct import conditions, load, predict, vectors

    torch.set_num_threads(4)
    cache, data = conditions("test"), read_pairs("test")
    trial = json.loads((ROOT / "test/comparison.json").read_text(encoding="utf-8"))
    indices = [r["condition_index"] for r in selected]
    offsets = np.cumsum(data["lengths"]) - data["lengths"]
    lens = cache["stops"][indices]
    spans = [slice(offsets[i], offsets[i]+n) for i,n in zip(cache["indices"][indices], lens)]
    if not np.array_equal(lens, [round(15*r["duration"]) for r in selected]):
        raise ValueError("Expected complete annotated recordings for all panel rows")
    audio = [data["speech"][sl] for sl in spans]
    target = np.concatenate([data["motion"][sl] for sl in spans]).reshape(-1, len(JOINTS), 6)
    recordings = cache["recordings"][indices]
    speakers = cache["speakers"][indices]
    if recordings.tolist() != [r["recording"] for r in selected]:
        raise ValueError("Panel recording mismatch")
    tracks = np.concatenate([read_playback(PANEL / f"{j}.bin", 4*int(n))
                             for j, n in enumerate(lens)], axis=1)
    summary = {
        "selection": "Lexicographically first scripted test recording per speaker and BEAT emotion. "
                     "Each speaker appears eight times. Prompts recur. No clip chosen using scores.",
        "protocol": "Seed 2026. Unity xyzw in BEAT axes at frames 2,6,..., matching 15 Hz targets. "
                    "Median per-recording correlation and position errors. Pooled pause scores. "
                    "Speed, active fraction and RMS wrist spread are equal-recording means. "
                    "Python raw excludes playback fades. Python blended replicates them for parity.",
        "duration_seconds": sum(r["duration"] for r in selected),
        "recordings": len(selected), "frames_15hz": int(lens.sum()),
        "manifest_sha256": file_hash(PANEL / "inputs.tsv"),
        "models": {}, "parity": {},
    }
    predictions, references = {}, {}
    playback = dict(zip(("audio", "embedding"), tracks))
    if legacy:
        from limb_training import export_direct_speech as original
        playback["legacy"] = np.concatenate([read_playback(PANEL / f"{j}.legacy.bin", 4*int(n), 1)[0]
                                             for j, n in enumerate(lens)])
        summary["legacy_note"] = ("Original Direct used 1,297 training recordings vs 1,285 in the "
                                  "matched models. Audio and embedding share the same training protocol "
                                  "but their weights differ. See ablate_emotion for the fixed-weight test.")
    for mode, generated in playback.items():
        if mode == "legacy":
            weights = PROJECT_ROOT / "runs/direct_speech/multiscale/best.pt"
            prior = json.loads(weights.with_name("test_metrics.json").read_text(encoding="utf-8"))
            if prior["manifest"] != str(data["manifest"]):
                raise ValueError("Legacy model evaluated on different test split")
            net, ck = original.load(weights)
            expected, asset, magic = prior["checkpoint"], "direct_speech", b"DSP1"
            raw = [original.predict(net, ck, x).numpy() for x in audio]
        else:
            weights = ROOT / mode / "best.pt"
            net, ck = load(weights)
            expected, asset, magic = trial["models"][mode]["checkpoint"], f"paired_{mode}", b"DSP2"
            codes = vectors(mode, cache)[indices]
            raw = [predict(net, ck, x, c).reshape(-1, 16, 6) for x, c in zip(audio, codes)]
        if ck["settings"]["seed"] != 2026 or file_hash(weights) != expected:
            raise ValueError("Unexpected seed or model")
        references[mode] = ck["ym"].numpy().reshape(len(JOINTS), 6)
        packed = PROJECT_ROOT / f"unity/EmoAnimLab/Assets/Resources/{asset}.bytes"
        with packed.open("rb") as model:
            if model.read(4) != magic or np.fromfile(model, "<i4", 3).tolist() != [7,16,12]:
                raise ValueError("Unexpected Unity model")
            if np.fromfile(model, "<i4", 16).tolist() != JOINTS:
                raise ValueError("Unexpected Unity joint order")
            rest = source_quats(np.fromfile(model, "<f4", 75*4).reshape(75,4)[JOINTS])
        blended = np.concatenate([faded_prediction(x, q, rest) for x,q in zip(audio, raw)])
        predictions["unity_" + mode] = generated
        predictions["raw_" + mode] = np.concatenate(raw)
        summary["parity"][mode] = {
            "actual_vs_python_blended": differences(generated, blended),
            "actual_vs_python_raw": differences(generated, predictions["raw_" + mode]),
        }
        if summary["parity"][mode]["actual_vs_python_blended"]["max_deg"] > 0.05:
            raise ValueError(f"{mode} playback differs from Python by more than 0.05 degrees")
    summary["model_difference"] = differences(*tracks)
    if legacy:
        summary["legacy_vs_embedding"] = differences(playback["legacy"], playback["embedding"])
        summary["legacy_vs_audio"] = differences(playback["legacy"], playback["audio"])
    positions = dict(lengths=lens, speakers=speakers, recordings=recordings, motion=target)
    measured = emotion_motion_eval.evaluate(positions, cache["labels"][indices], predictions)["models"]
    truth = active_labels(target, lens)
    for key, poses in predictions.items():
        reference = references[key.split("_", 1)[1]]
        metrics = speech_metrics.evaluate(poses, target, reference, lens, speakers, recordings)
        add_counts(metrics, active_labels(poses, lens), truth)
        scores = metrics["summary"]
        motion = measured[key]["macro"]
        means = ("active_fraction", "spread_mm", "speed_m_s")
        summary["recorded"] = {k: motion["true_"+k] for k in means}
        summary["models"][key] = {
            **{k: scores[k] for k in ("timing_corr", "wrist_error_mm", "valid_timing")},
            **{k: scores["pooled"][k] for k in ("pause_recall", "pause_f1", "pause_precision")},
            **{k: motion[k] for k in means},
            "timing_per_speaker": {k: vals["timing_corr"] for k, vals in metrics["by_speaker"].items()},
        }
    for key in ("unity", "raw"):
        a, b = [measured[key+"_"+m]["per_recording"] for m in ("audio", "embedding")]
        summary[key+"_embedding_timing_wins"] = sum(y["timing_corr"] > x["timing_corr"]
            for x, y in zip(a, b) if None not in (x["timing_corr"], y["timing_corr"]))
        if legacy:
            prev = measured[key+"_legacy"]["per_recording"]
            summary[key+"_embedding_timing_wins_vs_legacy"] = sum(y["timing_corr"] > x["timing_corr"]
                for x, y in zip(prev, b) if None not in (x["timing_corr"], y["timing_corr"]))
    details = {name: m["per_recording"] for name,m in measured.items()}
    for name, values in (("per_recording", details), ("summary", summary)):
        (PANEL / f"{name}.json").write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--legacy", action="store_true", help="Also score the original Unity Direct model")
    args = parser.parse_args()
    selected = panel()
    path = PANEL / "inputs.tsv"
    if args.prepare:
        PANEL.mkdir(parents=True, exist_ok=True)
        path.write_bytes(manifest_text(selected).encode("ascii"))
        print(path, len(selected), "WAV files,", sum(r["duration"] for r in selected), "seconds")
    else:
        if path.read_text(encoding="utf-8") != manifest_text(selected):
            raise ValueError("Panel selection changed. Regenerate the Unity outputs.")
        score(selected, legacy=args.legacy)


if __name__ == "__main__":
    main()
