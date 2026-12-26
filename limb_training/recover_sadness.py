"""Recover verified training BVHs whose available frames end within 100 ms."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from limb_training.config import PROJECT_ROOT, file_hash, read_config, read_jsonl, resolve
from preprocessing.audio import read_wav_header
from preprocessing.motion import preprocess
from preprocessing.skeleton import read_bvh_header, signature
from preprocessing.verify_emotion_annotations import filename_emotion, read_segments


DEFAULT_PROTOCOL = PROJECT_ROOT / "runs/limb_three_class_20261212/protocol.json"
DEFAULT_AUDIT = PROJECT_ROOT / "manifests/emotion_audit"
MAX_SHORTFALL_SECONDS = 0.1
FRAME_COUNT = re.compile(rb"^(\s*Frames:\s*)[0-9]+([\t ]*\r?\n)$", re.IGNORECASE)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_records_by_id(path):
    rows = read_jsonl(path)
    indexed = {row["recording_id"]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Repeated recording ID in {path}")
    return indexed


def candidate_rows(config, audit_root, protocol_path):
    splits = resolve(config, "splits")
    split_report = read_json(splits / "split_report.json")
    held_speakers = set(split_report["validation_speakers"] + split_report["test_speakers"])
    protocol = read_json(protocol_path)
    held_prompts = set(protocol["validation_prompts_excluded_from_probe_and_adapter_training"])
    validation = audit_root / "emotion_ready/beat_validation.jsonl"
    if file_hash(validation) != protocol["label_sha256"]["validation"]:
        raise ValueError("Validation annotations differ from the pilot protocol")
    validation_prompts = set()
    for row in read_jsonl(validation):
        parts = Path(row["motion_path"]).stem.split("_")
        if parts[2] == "0":
            validation_prompts.update(range(int(parts[3]), int(parts[4]) + 1))
    if held_prompts != validation_prompts:
        raise ValueError("Validation prompt exclusion differs from the pilot protocol")

    cache_root = resolve(config, "cache_root")
    report = read_json(cache_root / "beat_train.report.json")
    split = splits / "beat_train.jsonl"
    cached = cache_root / "beat_train.jsonl"
    if file_hash(split) != report["manifest_sha256"] or file_hash(cached) != report["index_sha256"]:
        raise ValueError("The Stage 1 training cache no longer matches its original split")
    original_train = read_records_by_id(split)
    valid_cache = read_records_by_id(cached)
    labels = read_records_by_id(audit_root / "recording_audit.jsonl")
    downloads = {row["recording_id"]: row for row in read_json(audit_root / "downloads.json")["files"]}
    for row in read_jsonl(cache_root / "beat_train.excluded.jsonl"):
        identity = row["recording_id"]
        if (row["dataset"] != "BEAT" or row["speaker_id"] in held_speakers
                or row["mirrored"] or not row["exclusion_reason"].startswith("Frame/channel mismatch: ")):
            continue
        stem = Path(row["motion_path"]).stem
        speaker, _, recording_type, first, last = stem.split("_")
        if recording_type != "0" or filename_emotion(stem) != 3:
            continue
        if held_prompts.intersection(range(int(first), int(last) + 1)):
            continue
        if (speaker != row["speaker_id"] or identity != f"{speaker}/{stem}"
                or Path(row["audio_path"]).stem != stem or identity in valid_cache
                or original_train.get(identity) != {key: value for key, value in row.items() if key != "exclusion_reason"}):
            raise ValueError(f"Uncertain verified training identity: {identity}")
        label, download = labels[identity], downloads[identity]
        if (label["status"] != "verified" or label["emotion_id"] != 3
                or label["emotion_annotation_status"] != "official_csv_and_documented_filename_agree"
                or file_hash(download["path"]) != label["emotion_annotation_sha256"]
                or download["url"] != label["emotion_label_source"]):
            raise ValueError(f"Uncertain official sadness provenance: {identity}")
        segments = read_segments(download["path"], row["motion_seconds"])
        if any(segment["emotion_id"] != 3 for segment in segments):
            raise ValueError(f"Official interval does not match sadness: {identity}")
        yield row, label, segments[-1]["end_seconds"]


def prefix_bytes(path, header):
    before = []
    with path.open("rb") as handle:
        for line in handle:
            before.append(line)
            if line.lstrip().startswith(b"Frame Time:"):
                break
        rows = handle.readlines()
    if not rows or not rows[-1].endswith(b"\n"):
        raise ValueError("No complete final BVH motion row")
    channels = header["skeleton"]["channel_count"]
    if any(len(line.split()) != channels for line in rows):
        raise ValueError("Inconsistent BVH row widths")
    values = np.loadtxt(rows, dtype=np.float32, ndmin=2)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite BVH motion")
    frame_count_lines = [i for i, line in enumerate(before) if FRAME_COUNT.fullmatch(line)]
    if len(frame_count_lines) != 1:
        raise ValueError("Cannot adjust a single declared frame count")
    index = frame_count_lines[0]
    match = FRAME_COUNT.fullmatch(before[index])
    before[index] = match[1] + str(len(rows)).encode("ascii") + match[2]
    return b"".join(before + rows), len(rows)


def recover(output, config_path="configs/limb_setup.json", audit_root=DEFAULT_AUDIT, protocol_path=DEFAULT_PROTOCOL):
    config = read_config(config_path)
    output = Path(output).resolve()
    audit_root, protocol_path = Path(audit_root), Path(protocol_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory for the training overlay")
    output.mkdir(parents=True, exist_ok=True)
    settings = config["motion"]
    fps, units = settings["target_fps"], settings["source_units_to_metres"]
    skeleton = read_json(resolve(config, "skeleton"))
    topology = skeleton["topology_signature"]
    recovered, checks = [], []
    for row, label, annotation_end in candidate_rows(config, audit_root, protocol_path):
        source = Path(row["motion_path"])
        source_hash = file_hash(source)
        header = read_bvh_header(source)
        if (not math.isfinite(header["frame_time"]) or not 0 < header["frame_time"]
                or header["fps"] != row["fps"] or header["frames"] != row["frames"]
                or header["skeleton"]["topology_signature"] != topology
                or header["skeleton"]["skeleton_signature"] != row["skeleton_signature"]
                or not np.isfinite([joint["offset"] for joint in header["skeleton"]["joints"]]).all()):
            raise ValueError(f"Motion hierarchy or timing changed: {source}")
        wave = read_wav_header(row["audio_path"])
        audio_end = wave["duration_seconds"]
        if (wave["sample_rate"] != row["audio_sample_rate"] or wave["channels"] != row["audio_channels"]
                or not row["pair_duration_check_passed"] or audio_end != row["audio_seconds"]
                or abs(audio_end - annotation_end) > MAX_SHORTFALL_SECONDS):
            raise ValueError(f"Uncertain audio and annotation coverage: {source}")

        data, count = prefix_bytes(source, header)
        motion_end = count * header["frame_time"]
        missing = (header["frames"] - count) * header["frame_time"]
        check = {"recording_id": row["recording_id"], "declared_frames": header["frames"], "complete_frames": count,
                 "header_shortfall_seconds": missing, "audio_end_seconds": audio_end, "annotation_end_seconds": annotation_end,
                 "original_bvh_sha256": source_hash, "annotation_sha256": label["emotion_annotation_sha256"]}
        if not (0 < missing <= MAX_SHORTFALL_SECONDS
                and abs(audio_end - motion_end) <= MAX_SHORTFALL_SECONDS
                and abs(annotation_end - motion_end) <= MAX_SHORTFALL_SECONDS):
            checks.append({**check, "status": "excluded_duration_mismatch"})
            continue

        recipe = {"method": "sadness_recovery_finite_complete_BVH_rows_only/v1", "original_bvh_sha256": source_hash,
                  "original_declared_frames": header["frames"], "complete_frames": count,
                  "source_units_to_metres": units, "target_fps": fps, "topology": topology}
        recipe_id = signature(recipe)
        with TemporaryDirectory(prefix="corrected_header_", dir=output) as temporary:
            copy = Path(temporary) / source.name
            copy.write_bytes(data)
            _, arrays, source_frames = preprocess(copy, topology, fps, units)
        if source_frames != count or file_hash(source) != source_hash:
            raise ValueError(f"BVH source changed during recovery: {source}")
        frames = min(len(arrays["rotations_6d"]), math.floor(min(audio_end, annotation_end) * fps))
        directory = output / "recordings" / recipe_id[:24]
        directory.mkdir(parents=True)
        for name, array in arrays.items():
            np.save(directory / f"{name}.npy", array if name == "offsets" else array[:frames], allow_pickle=False)
        row = {key: value for key, value in row.items() if key != "exclusion_reason"}
        annotation = {key: value for key, value in label.items() if key.startswith("emotion")}
        recovered.append({**row, **annotation, "cache_directory": str(directory), "cache_frames": frames,
                          "recipe_id": recipe_id, "emotion_annotation_duration_seconds": frames / fps,
                          "original_emotion_annotation_duration_seconds": annotation_end,
                          "recovery_status": "training_only_verified_complete_BVH_prefix"})
        metadata = {**check, "recipe": recipe, "recipe_id": recipe_id, "frames": frames, "fps": fps,
                    "source": str(source), "status": "recovered_for_training", "usable_seconds": frames / fps}
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        checks.append({**check, "status": "recovered_for_training", "usable_seconds": frames / fps})

    index = output / "recovered_train.jsonl"
    index.write_text("".join(json.dumps(row) + "\n" for row in recovered), encoding="utf-8")
    (output / "recovery_report.json").write_text(json.dumps({"scope": "train only", "recovered_recordings": len(recovered),
        "policy": "Repair declared frame count in a temporary copy. Use complete numeric rows and bounded audio/label coverage only. No padding. Retain original official labels.",
        "duration_tolerance_seconds": MAX_SHORTFALL_SECONDS, "protocol_sha256": file_hash(protocol_path),
        "training_index_sha256": file_hash(index), "records": checks}, indent=2) + "\n", encoding="utf-8")
    return recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", default="configs/limb_setup.json")
    parser.add_argument("--audit-root", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    rows = recover(args.output, args.config, args.audit_root, args.protocol)
    print(f"Recovered {len(rows)} verified training takes: {args.output / 'recovered_train.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
