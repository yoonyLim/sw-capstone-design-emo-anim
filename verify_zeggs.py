"""Inspect extracted ZEGGS BVH/WAV pairs without changing dataset files."""
from collections import Counter
from pathlib import Path
import csv
import json
import wave

ROOT = Path(r"D:\Capstone_Project\ZEGGS")


def inspect_bvh(path):
    joints, channels = [], 0
    declared_frames = actual_frames = 0
    frame_time = None
    row_errors = 0
    motion = False
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            text = line.strip()
            if text.startswith(("ROOT ", "JOINT ")):
                joints.append(text.split(maxsplit=1)[1])
            elif text.startswith("CHANNELS "):
                channels += int(text.split()[1])
            elif text == "MOTION":
                motion = True
            elif motion and text.startswith("Frames:"):
                declared_frames = int(text.split(":", 1)[1])
            elif motion and text.startswith("Frame Time:"):
                frame_time = float(text.split(":", 1)[1])
            elif motion and frame_time is not None and text:
                actual_frames += 1
                row_errors += len(text.split()) != channels
    if frame_time is None or frame_time <= 0:
        raise ValueError(f"Invalid BVH frame time: {path}")
    return {
        "joints": len(joints), "joint_names": joints, "channels": channels,
        "frames": declared_frames, "actual_frames": actual_frames,
        "fps": 1 / frame_time, "motion_seconds": declared_frames * frame_time,
        "invalid_channel_rows": row_errors,
    }


def main():
    clean_dirs = [p for p in (ROOT / "raw").rglob("clean") if p.is_dir()]
    if len(clean_dirs) != 1:
        raise RuntimeError(f"Expected one clean directory, found {clean_dirs}")
    clean = clean_dirs[0]
    motions = {p.stem: p for p in clean.rglob("*.bvh")}
    audios = {p.stem: p for p in clean.rglob("*.wav")}
    rows, issues = [], []
    for name in sorted(motions.keys() & audios.keys()):
        motion = inspect_bvh(motions[name])
        with wave.open(str(audios[name]), "rb") as handle:
            sample_rate = handle.getframerate()
            audio_seconds = handle.getnframes() / sample_rate
            audio_channels = handle.getnchannels()
        row = {
            "sequence": name, "source_recording_id": name.split("_", 1)[0],
            "is_mirrored": "_mirror_" in name,
            "bvh_path": str(motions[name]), "wav_path": str(audios[name]),
            **{k: v for k, v in motion.items() if k != "joint_names"},
            "audio_sample_rate": sample_rate, "audio_channels": audio_channels,
            "audio_seconds": audio_seconds,
            "duration_difference_seconds": audio_seconds - motion["motion_seconds"],
        }
        rows.append(row)
        if motion["frames"] != motion["actual_frames"] or motion["invalid_channel_rows"]:
            issues.append({"sequence": name, "issue": "BVH frame/channel mismatch"})
    with (ROOT / "provenance" / "clean_pairs.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["sequence"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "clean_directory": str(clean), "bvh_files": len(motions), "wav_files": len(audios),
        "paired_sequences": len(rows), "missing_audio": sorted(motions.keys() - audios.keys()),
        "unique_source_recordings": len({r["source_recording_id"] for r in rows}),
        "original_pairs": sum(not r["is_mirrored"] for r in rows),
        "mirrored_pairs": sum(r["is_mirrored"] for r in rows),
        "original_motion_minutes": sum(r["motion_seconds"] for r in rows if not r["is_mirrored"]) / 60,
        "missing_motion": sorted(audios.keys() - motions.keys()),
        "joint_counts": dict(Counter(str(r["joints"]) for r in rows)),
        "fps_counts": dict(Counter(str(round(r["fps"], 3)) for r in rows)),
        "total_motion_minutes": sum(r["motion_seconds"] for r in rows) / 60,
        "maximum_absolute_duration_difference_seconds": max((abs(r["duration_difference_seconds"]) for r in rows), default=0),
        "structural_issues": issues,
        "note": "Duration agreement is a structural check, not proof of precise audiovisual alignment. No model evaluation or retargeting has been performed.",
        "split_policy": "Group original and mirrored variants by source_recording_id before assigning development and test splits.",
    }
    (ROOT / "provenance" / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if not rows or issues or summary["missing_audio"] or summary["missing_motion"]:
        raise RuntimeError("Dataset inspection found missing pairs or structural issues")


if __name__ == "__main__":
    main()
