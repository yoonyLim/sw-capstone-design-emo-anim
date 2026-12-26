"""Audit official BEAT CSV intervals and filename categories without changing caches."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from limb_training.config import file_hash, read_jsonl


EMOTIONS = ("neutral", "happiness", "anger", "sadness", "contempt", "surprise", "fear", "disgust")
RANGES = ((0, 64), (65, 72), (73, 80), (81, 86), (87, 94), (95, 102), (103, 110), (111, 118))


def filename_emotion(stem):
    parts = stem.split("_")
    if len(parts) != 5:
        raise ValueError("Expected speaker_name_type_start_end")
    speaker, recording_type, first, last = int(parts[0]), int(parts[2]), int(parts[3]), int(parts[4])
    if not 1 <= speaker <= 30 or recording_type not in range(8) or first > last or first < 0:
        raise ValueError("Invalid speaker/type/sequence range")
    if recording_type % 2:
        if last > 12:
            raise ValueError("Conversation sequence exceeds documented range")
        return 0
    ids = [index for index, (low, high) in enumerate(RANGES) if low <= first <= last <= high]
    if len(ids) != 1:
        raise ValueError("Unknown or mixed-emotion speech sequence range")
    return ids[0]


def read_segments(path, duration, tolerance=0.1):
    segments = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if not row or not any(value.strip() for value in row):
                continue
            if len(row) != 5:
                raise ValueError("Expected category,start,end,duration,emotion_id")
            category, start, end, length, identifier = row
            start, end, length, identifier = float(start), float(end), float(length), int(identifier)
            if not all(math.isfinite(value) for value in (start, end, length)):
                raise ValueError("Nonfinite annotation time")
            if identifier not in range(8) or start < 0 or end <= start or abs(end - start - length) > 0.001:
                raise ValueError("Invalid emotion ID or interval/duration")
            raw_category = category.strip().lower()
            # The authors' CSVs consistently spell neutral as "netural".
            # Accept this exact source spelling only with ID 0; verify filename too.
            canonical_category = "00_neutral" if raw_category == "00_netural" and identifier == 0 else raw_category
            if canonical_category != f"{identifier:02d}_{EMOTIONS[identifier]}":
                raise ValueError("CSV category text disagrees with official ID taxonomy")
            segments.append({"start_seconds": start, "end_seconds": end, "emotion_id": identifier,
                             "emotion": EMOTIONS[identifier], "source_category_text": category})
    if not segments:
        raise ValueError("Empty annotations")
    previous = 0.
    for segment in segments:
        if abs(segment["start_seconds"] - previous) > 0.001:
            raise ValueError("Unsorted, overlapping or gapped intervals")
        previous = segment["end_seconds"]
    if abs(previous - duration) > tolerance:
        raise ValueError(f"Annotation endpoint {previous} differs from motion duration {duration}")
    return segments


def verify_categories(segments, expected):
    if any(segment["emotion_id"] != expected for segment in segments):
        raise ValueError("Official CSV disagrees with official filename convention")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=Path("manifests/emotion_audit"))
    parser.add_argument("--cache-root", type=Path, default=Path("D:/Capstone_Project/emo_anim_cache/v2"))
    args = parser.parse_args()
    root = args.audit_root
    downloads = json.loads((root / "downloads.json").read_text())
    files = {row["recording_id"]: row for row in downloads["files"]}
    provenance = json.loads((root / "source.json").read_text())
    provenance["readme_sha256"] = file_hash(root / "official_beat_README.md")
    records = read_jsonl(Path("manifests/paired_recordings.jsonl"))
    audits, labels, segments_report = [], {}, []
    for row in records:
        if row["dataset"] != "BEAT":
            continue
        identity = row["recording_id"]
        audit = {"dataset": "BEAT", "recording_id": identity, "speaker_id": row["speaker_id"],
                 "pair_duration_check_passed": row["pair_duration_check_passed"]}
        try:
            source = files[identity]
            if "error" in source:
                raise ValueError(source["error"])
            audit.update(source_url=source["url"], source_sha256=source["sha256"])
            if file_hash(Path(source["path"])) != source["sha256"]:
                raise ValueError("Downloaded CSV fingerprint mismatch")
            stem = Path(row["motion_path"]).stem
            if Path(row["audio_path"]).stem != stem or stem != identity.split("/")[-1] or stem.split("_")[0] != row["speaker_id"]:
                raise ValueError("Recording/audio/motion/speaker identity mismatch")
            expected = filename_emotion(stem)
            audit["filename_emotion"] = EMOTIONS[expected]
            segments = read_segments(source["path"], row["motion_seconds"])
            audit["csv_emotions"] = sorted({segment["emotion"] for segment in segments})
            verify_categories(segments, expected)
            label = {"emotion": EMOTIONS[expected], "emotion_id": expected, "emotion_label_source": source["url"],
                     "emotion_annotation_sha256": source["sha256"],
                     "emotion_annotation_status": "official_csv_and_documented_filename_agree",
                     "emotion_annotation_duration_seconds": segments[-1]["end_seconds"]}
            labels[identity] = label
            audit.update(status="verified", **label)
            for segment in segments:
                segments_report.append({"dataset": "BEAT", "recording_id": identity, **segment,
                                        "source_url": source["url"], "source_sha256": source["sha256"]})
        except (OSError, ValueError, KeyError) as error:
            audit.update(status="unresolved", error=str(error))
        audits.append(audit)
    annotated = root / "annotated_splits"
    annotated.mkdir(exist_ok=True)
    split_counts = {}
    for path in sorted(Path("manifests/splits").glob("*.jsonl")):
        updated = []
        for row in read_jsonl(path):
            if row["dataset"] == "BEAT" and row["recording_id"] in labels:
                row.update(labels[row["recording_id"]])
            updated.append(row)
        (annotated / path.name).write_text("".join(json.dumps(row) + "\n" for row in updated), encoding="utf-8")
        split_counts[path.stem] = {"records": len(updated), "verified_records": sum(row.get("emotion_annotation_status") is not None for row in updated),
                                  "emotion_counts": dict(Counter(row["emotion"] for row in updated if row.get("emotion")))}
    # Join against the exact valid cache population, not the pre-exclusion manifest.
    cache_counts = {}
    ready_root = root / "emotion_ready"
    ready_root.mkdir(exist_ok=True)
    for split in ("beat_train", "beat_validation", "beat_test"):
        rows = read_jsonl(args.cache_root / (split + ".jsonl"))
        windows, recordings = Counter(), Counter()
        missing, eligible = [], []
        for row in rows:
            label = labels.get(row["recording_id"])
            if label is None:
                missing.append(row["recording_id"])
                continue
            recordings[label["emotion"]] += 1
            windows[label["emotion"]] += max(0, (row["cache_frames"] - 64) // 64 + 1)
            eligible.append({**row, **label})
        ready_path = ready_root / (split + ".jsonl")
        ready_path.write_text("".join(json.dumps(row) + "\n" for row in eligible), encoding="utf-8")
        cache_counts[split] = {"valid_cached_recordings": len(rows), "verified_recordings": sum(recordings.values()),
                               "recordings_by_emotion": dict(recordings), "windows_by_emotion": dict(windows),
                               "unresolved_recordings": missing, "annotated_index": str(ready_path.resolve()),
                               "annotated_index_sha256": file_hash(ready_path)}
    with (root / "emotion_labels_verified.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("dataset", "recording_id", "emotion", "label_source"))
        writer.writeheader()
        for identity, label in sorted(labels.items()):
            writer.writerow({"dataset": "BEAT", "recording_id": identity, "emotion": label["emotion"], "label_source": label["emotion_label_source"]})
    for name, rows in (("recording_audit.jsonl", audits), ("verified_segments.jsonl", segments_report)):
        (root / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summary = {"audited_at_utc": datetime.now(timezone.utc).isoformat(), "official_documentation": provenance,
               "mirror_revision": downloads["mirror_revision"], "taxonomy": dict(enumerate(EMOTIONS)),
               "manifest_sha256": file_hash(Path("manifests/paired_recordings.jsonl")),
               "beat_recordings_audited": len(audits), "verified_recordings": len(labels),
               "unresolved": [row for row in audits if row["status"] != "verified"],
               "emotion_counts": dict(Counter(label["emotion"] for label in labels.values())),
               "source_category_spellings": dict(Counter(segment["source_category_text"] for segment in segments_report)),
               "accepted_source_spelling_alias": {"00_netural": "00_neutral (only with numeric ID 0 and matching filename category)"},
               "split_counts": split_counts, "cache_coverage": cache_counts,
               "verification_scope": "Official dataset category/ID/timing consistency and identity checks; not independent perceptual relabeling. Motion endpoint tolerance 0.1s accommodates source BVH frame-time rounding. Audio-motion duration checks do not prove fine-grained synchronization.",
               "legacy_audio_loader": "Filename ranges match the documented taxonomy for validated records; its silent neutral fallback and audio-load-error fallback remain unsuitable for annotation verification. Existing audio weights/split leakage have not been audited by this report.",
               "preservation": "Original reconstruction manifests, cache indices, normalization, checkpoint and splits were not rewritten. Annotated copies preserve original membership; ZEGGS styles remain separate."}
    (root / "annotation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"audited": len(audits), "verified": len(labels), "unresolved": len(summary["unresolved"]),
                      "cache_coverage": {key: {field: value[field] for field in ("valid_cached_recordings", "verified_recordings")}
                                         for key, value in cache_counts.items()},
                      "report": str((root / "annotation_report.json").resolve())}, indent=2))


if __name__ == "__main__":
    main()
