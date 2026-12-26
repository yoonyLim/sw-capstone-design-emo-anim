"""Build recording-level input/target pairs; never invent missing emotion labels."""
import argparse
import csv
import json
from pathlib import Path
from preprocessing.audio import read_wav_header
from preprocessing.skeleton import read_bvh_header
from project_env import get_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beat-motion", type=Path, default=get_path("BEAT_MOTION_ROOT"))
    parser.add_argument("--beat-audio", type=Path, default=get_path("BEAT_AUDIO_ROOT"))
    parser.add_argument("--zeggs", type=Path, default=get_path("ZEGGS_ROOT", "D:/Capstone_Project/ZEGGS/raw/clean"))
    parser.add_argument("--zeggs-info", type=Path, default=Path("D:/Capstone_Project/ZEGGS/provenance/info.csv"))
    parser.add_argument("--labels-csv", type=Path, help="Verified recording labels: dataset,recording_id,emotion,label_source")
    parser.add_argument("--output", type=Path, default=Path("manifests/paired_recordings.jsonl"))
    parser.add_argument("--duration-tolerance", type=float, default=0.1, help="Conservative pair-duration screening, not proof of alignment")
    args = parser.parse_args()
    if args.duration_tolerance < 0:
        parser.error("duration tolerance must be nonnegative")
    labels = {}
    if args.labels_csv:
        with args.labels_csv.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (row["dataset"], row["recording_id"])
                if key in labels or not row["emotion"] or not row["label_source"]:
                    raise ValueError(f"Duplicate or incomplete emotion annotation: {key}")
                labels[key] = row
    styles = {}
    with args.zeggs_info.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            styles[Path(row["anim_bvh"]).stem] = row
    for path in (args.beat_motion, args.beat_audio, args.zeggs):
        if path is None or not path.is_dir():
            parser.error(f"Dataset directory missing: {path}")
    records, issues = [], []
    for dataset, motion_root, audio_root in (("BEAT", args.beat_motion, args.beat_audio),
                                              ("ZEGGS", args.zeggs, args.zeggs)):
        for path in sorted(motion_root.rglob("*.bvh")):
            try:
                relative = path.relative_to(motion_root)
                audio = audio_root / relative.with_suffix(".wav")
                if not audio.exists():
                    raise ValueError(f"Missing paired WAV: {audio}")
                header = read_bvh_header(path)
                audio_header = read_wav_header(audio)
                rate, channels = audio_header["sample_rate"], audio_header["channels"]
                duration = audio_header["duration_seconds"]
                source_name = path.stem
                style = None
                if dataset == "ZEGGS":
                    source_name = source_name.replace("_mirror_x_1_0", "").replace("_x_1_0", "")
                    if source_name not in styles:
                        raise ValueError(f"No official ZEGGS style metadata: {source_name}")
                    style = styles[source_name]["style"]
                recording_id = relative.with_suffix("").as_posix() if dataset == "BEAT" else source_name
                label = labels.get((dataset, recording_id))
                records.append({
                    "dataset": dataset, "recording_id": recording_id,
                    "source_group": dataset + ":" + recording_id,
                    "variant_id": path.stem, "mirrored": "_mirror_" in path.stem,
                    "speaker_id": path.stem.split("_", 1)[0] if dataset == "BEAT" else "zeggs_actor_1",
                    "motion_path": str(path.resolve()), "audio_path": str(audio.resolve()),
                    "frames": header["frames"], "fps": header["fps"],
                    "motion_seconds": header["duration_seconds"], "audio_seconds": duration,
                    "audio_sample_rate": rate, "audio_channels": channels,
                    "audio_format": audio_header["format"],
                    "duration_difference_seconds": duration - header["duration_seconds"],
                    "pair_duration_check_passed": abs(duration - header["duration_seconds"]) <= args.duration_tolerance,
                    "alignment_status": "duration_only_checked" if abs(duration - header["duration_seconds"]) <= args.duration_tolerance else "needs_review",
                    "topology_signature": header["skeleton"]["topology_signature"],
                    "skeleton_signature": header["skeleton"]["skeleton_signature"],
                    "style": style, "emotion": label["emotion"] if label else None,
                    "emotion_label_source": label["label_source"] if label else None,
                    "style_label_source": str(args.zeggs_info.resolve()) if style else None,
                })
            except Exception as error:
                issues.append({"path": str(path), "error": str(error)})
        print(f"Scanned {dataset}", flush=True)
    unused = set(labels) - {(r["dataset"], r["recording_id"]) for r in records}
    if unused:
        raise ValueError(f"Annotations do not match paired recordings: {sorted(unused)[:10]}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    with args.output.with_name("emotion_labels_template.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("dataset", "recording_id", "emotion", "label_source"))
        writer.writeheader()
        for dataset, recording_id in sorted({(r["dataset"], r["recording_id"]) for r in records if r["dataset"] == "BEAT"}):
            writer.writerow({"dataset": dataset, "recording_id": recording_id,
                             "emotion": labels.get((dataset, recording_id), {}).get("emotion", ""),
                             "label_source": labels.get((dataset, recording_id), {}).get("label_source", "")})
    summary = {"paired_recordings": len(records), "datasets": {
        name: sum(r["dataset"] == name for r in records) for name in ("BEAT", "ZEGGS")},
        "verified_emotion_labels": sum(r["emotion"] is not None for r in records),
        "duration_tolerance_seconds": args.duration_tolerance,
        "pairs_requiring_alignment_review": sum(not r["pair_duration_check_passed"] for r in records),
        "issues": issues, "note": "ZEGGS styles are not automatically mapped to BEAT emotions. Unverified emotions remain null."}
    args.output.with_name("manifest_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
