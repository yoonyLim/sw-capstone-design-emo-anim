"""Versioned memory-mappable BEAT caches, with normalization fit on train only."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
import numpy as np
from preprocessing.motion import preprocess
from preprocessing.skeleton import signature
from limb_training.config import read_config, resolve, read_jsonl, file_hash

CACHE_VERSION = 2


def prepare_record(record, root, settings, topology, max_frames):
    source = Path(record["motion_path"])
    identity = signature({"dataset": record["dataset"], "recording": record["recording_id"], "variant": record["variant_id"]})[:24]
    directory = root / "recordings" / identity
    metadata_path = directory / "metadata.json"
    stat = source.stat()
    recipe = {"version": CACHE_VERSION, "target_fps": settings["target_fps"],
              "source_units_to_metres": settings["source_units_to_metres"],
              "max_source_frames": max_frames, "topology": topology,
              "source_bytes": stat.st_size, "source_mtime_ns": stat.st_mtime_ns}
    recipe_id = signature(recipe)
    if metadata_path.exists():
        cached = json.loads(metadata_path.read_text())
        if cached.get("recipe_id") == recipe_id and all((directory / (name + ".npy")).is_file() for name in ("rotations_6d", "root_translation", "root_velocity", "offsets")):
            return {**record, "cache_directory": str(directory.resolve()), "cache_frames": cached["frames"], "recipe_id": recipe_id}
    header, arrays, source_frames = preprocess(source, topology, settings["target_fps"], settings["source_units_to_metres"], max_frames)
    directory.mkdir(parents=True, exist_ok=True)
    # Metadata is the completion marker and must disappear before arrays change.
    if metadata_path.exists():
        metadata_path.unlink()
    for name, values in arrays.items():
        np.save(directory / (name + ".npy"), values, allow_pickle=False)
    metadata = {"recipe_id": recipe_id, "recipe": recipe, "source_sha256": file_hash(source),
                "source_path": str(source), "source_fps": header["fps"],
                "source_frames_processed": source_frames, "source_frames_declared": header["frames"],
                "frames": len(arrays["rotations_6d"]), "fps": settings["target_fps"],
                "rotation_representation": "6d_first_two_matrix_rows",
                "coordinate_system": "source BVH axes, Y-up; translations and offsets in metres",
                "skeleton_signature": header["skeleton"]["skeleton_signature"],
                "topology_signature": topology, "original_record": record}
    temporary = directory / "metadata.tmp"
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary.replace(metadata_path)
    return {**record, "cache_directory": str(directory.resolve()), "cache_frames": metadata["frames"], "recipe_id": recipe_id}


def compute_stats(rows, output, train_manifest_hash):
    moments = {}
    for row in rows:
        directory = Path(row["cache_directory"])
        for name in ("rotations_6d", "root_velocity"):
            values = np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
            for start in range(0, len(values), 2048):
                block = np.asarray(values[start:start + 2048], dtype=np.float64)
                n = len(block)
                mean = block.mean(axis=0)
                m2 = ((block - mean) ** 2).sum(axis=0)
                if name not in moments:
                    moments[name] = [n, mean, m2]
                else:
                    count, previous_mean, previous_m2 = moments[name]
                    delta = mean - previous_mean
                    total = count + n
                    moments[name] = [total, previous_mean + delta * n / total,
                                     previous_m2 + m2 + delta ** 2 * count * n / total]
    if not moments:
        raise ValueError("Cannot fit normalization with no training caches")
    arrays = {}
    for name, (count, mean, m2) in moments.items():
        arrays[name + "_mean"] = mean.astype(np.float32)
        std = np.sqrt(m2 / count)
        arrays[name + "_std"] = np.where(std < 1e-3, 1.0, std).astype(np.float32)
    np.savez(output / "train_stats.npz", **arrays)
    provenance = {"fit_split": "beat_train", "recordings": len(rows),
                  "frames": moments["rotations_6d"][0], "train_manifest_sha256": train_manifest_hash,
                  "training_cache_recipe_ids": [r["recipe_id"] for r in rows],
                  "note": "Statistics normalize model inputs only; targets/output are physical 6D rotations."}
    (output / "train_stats.json").write_text(json.dumps(provenance, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/limb_setup.json")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--splits", nargs="+", default=["beat_train", "beat_validation", "beat_test"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Debug: first N recordings per split")
    parser.add_argument("--max-source-frames", type=int, help="Debug: truncate each source recording")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1) or (args.max_source_frames is not None and args.max_source_frames < 2):
        parser.error("Invalid worker/limit/frame count")
    if any(s not in ("beat_train", "beat_validation", "beat_test") for s in args.splits):
        parser.error("ZEGGS needs retargeting; only canonical BEAT splits are supported")
    config = read_config(args.config)
    if config["motion"]["target_fps"] <= 0 or config["motion"]["source_units_to_metres"] <= 0:
        parser.error("Target FPS and length scale must be positive")
    root = (args.cache_root or resolve(config, "cache_root")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    topology = json.loads(resolve(config, "skeleton").read_text())["topology_signature"]
    all_reports = {}
    start_time = time.monotonic()
    for split in args.splits:
        manifest = resolve(config, "splits") / (split + ".jsonl")
        all_rows = read_jsonl(manifest)
        rows = all_rows[:args.limit] if args.limit else all_rows
        outputs, failures, excluded = {}, [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(prepare_record, row, root, config["motion"], topology, args.max_source_frames): i for i, row in enumerate(rows)}
            for job in as_completed(jobs):
                index = jobs[job]
                try:
                    outputs[index] = job.result()
                except ValueError as error:
                    excluded.append({**rows[index], "exclusion_reason": str(error)})
                except Exception as error:
                    failures.append({"recording": rows[index]["recording_id"], "error": str(error)})
                completed = len(outputs) + len(failures) + len(excluded)
                if completed % 10 == 0 or completed == len(rows):
                    print(f"{split}: {completed}/{len(rows)}; excluded={len(excluded)}; failures={len(failures)}; elapsed={time.monotonic() - start_time:.0f}s", flush=True)
        prepared = [outputs[i] for i in sorted(outputs)]
        index_path = root / (split + ".jsonl")
        index_path.write_text("".join(json.dumps(r) + "\n" for r in prepared), encoding="utf-8")
        (root / (split + ".excluded.jsonl")).write_text("".join(json.dumps(r) + "\n" for r in sorted(excluded, key=lambda r: r["recording_id"])), encoding="utf-8")
        report = {"cache_version": CACHE_VERSION, "split": split, "scope_records": len(rows),
                  "manifest_records": len(all_rows), "prepared_records": len(prepared),
                  "full_split": args.limit is None and args.max_source_frames is None,
                  "complete": not failures, "manifest_sha256": file_hash(manifest),
                  "index_sha256": file_hash(index_path), "target_fps": config["motion"]["target_fps"],
                  "unit_scale": config["motion"]["source_units_to_metres"], "failures": failures}
        report["excluded_records"] = len(excluded)
        report["exclusion_policy"] = "Reject structural/nonfinite/topology-invalid motion. Preserve source files; retain exclusion reasons. Infrastructure errors make the cache incomplete."
        (root / (split + ".report.json")).write_text(json.dumps(report, indent=2))
        all_reports[split] = report
        if split == "beat_train" and not failures:
            compute_stats(prepared, root, file_hash(manifest))
    (root / "preprocessing_report.json").write_text(json.dumps(all_reports, indent=2))
    if any(r["failures"] for r in all_reports.values()):
        raise SystemExit(1)
    print("Preprocessing complete:", root, flush=True)


if __name__ == "__main__":
    main()
