"""Audit full cache populations and run finite CUDA forwards without training."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate
from limb_training.config import read_config, resolve, read_jsonl, file_hash
from limb_training.dataset import CachedMotionDataset, load_stats
from limb_training.models import LimbAutoencoder
from limb_training.losses import reconstruction_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/limb_setup.json")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, default=Path("manifests/preprocessing_summary.json"))
    args = parser.parse_args()
    config = read_config(args.config)
    root = resolve(config, "cache_root")
    motion, settings = config["motion"], config["training"]
    skeleton = json.loads(resolve(config, "skeleton").read_text())
    mapping = json.loads(resolve(config, "body_parts").read_text())
    if skeleton["topology_signature"] != mapping["topology_signature"]:
        raise ValueError("Skeleton/part mapping mismatch")
    parents = [joint["parent"] for joint in skeleton["joints"]]
    stats = load_stats(root)
    if any(not np.isfinite(value).all() for value in stats.values()):
        raise ValueError("Nonfinite normalization statistics")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    model = LimbAutoencoder(mapping, stats, settings["limb_channels"]).to(device).eval()
    amp = device.type == "cuda" and settings["mixed_precision"] == "float16"
    splits, identities, speakers = {}, {}, {}
    cache_bytes = 0
    for split in ("beat_train", "beat_validation", "beat_test"):
        report = json.loads((root / (split + ".report.json")).read_text())
        if report["target_fps"] != motion["target_fps"] or report["unit_scale"] != motion["source_units_to_metres"]:
            raise ValueError("Cache FPS/units mismatch")
        if report["manifest_sha256"] != file_hash(resolve(config, "splits") / (split + ".jsonl")):
            raise ValueError("Source split changed since preprocessing")
        data = CachedMotionDataset(root, split, motion["window_frames"], motion["stride_frames"])
        identities[split] = {(row["dataset"], row["recording_id"]) for row in data.rows}
        speakers[split] = {row["speaker_id"] for row in data.rows}
        excluded = read_jsonl(root / (split + ".excluded.jsonl"))
        if len(excluded) != report["excluded_records"]:
            raise ValueError("Exclusion count mismatch")
        for row in data.rows:
            cache_bytes += sum(path.stat().st_size for path in Path(row["cache_directory"]).glob("*.npy"))
        checks = []
        for index in sorted({0, len(data) // 2, len(data) - 1}):
            batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                     for key, value in default_collate([data[index]]).items()}
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                predicted = model(batch["motion"], batch["root_velocity"])
            loss, _ = reconstruction_loss(predicted, batch["motion"], batch["offsets"], parents,
                                           mapping["parts"], motion["target_fps"], settings["loss_weights"])
            if not torch.isfinite(predicted).all() or not torch.isfinite(loss):
                raise ValueError("Nonfinite forward/loss on full cache")
            checks.append({"window_index": index, "finite_loss": loss.item()})
        splits[split] = {**report, "frames": sum(row["cache_frames"] for row in data.rows),
                         "speakers": sorted(speakers[split]),
                         "windows": len(data), "forward_checks": checks,
                         "exclusion_reasons": dict(Counter(row["exclusion_reason"].split(":")[0] for row in excluded))}
        data.close()
    names = list(identities)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            if identities[name] & identities[other]:
                raise ValueError("Recording leakage between cached splits")
            if speakers[name] & speakers[other]:
                raise ValueError("Speaker leakage between cached splits")
    result = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "ready_for_reconstruction_training": True,
              "cache_root": str(root), "splits": splits, "array_bytes": cache_bytes,
              "normalization": json.loads((root / "train_stats.json").read_text()),
              "stats_sha256": file_hash(root / "train_stats.npz"),
              "parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
              "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "emotion_conditioning": False, "zeggs_retargeted": False,
              "note": "Forward checks use random initialization; finite losses verify setup, not model accuracy. Source length scale 0.01 is a project assumption."}
    # Recipe lists remain in the cache provenance; use its fingerprint in this compact report.
    result["normalization"].pop("training_cache_recipe_ids")
    result["normalization"]["provenance_sha256"] = file_hash(root / "train_stats.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"ready": True, "splits": {name: {key: row[key] for key in ("prepared_records", "excluded_records", "frames", "windows")} for name, row in splits.items()}, "array_GiB": cache_bytes / 1024 ** 3, "report": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
