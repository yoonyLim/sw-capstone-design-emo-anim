"""Frozen-checkpoint reconstruction evaluation on disjoint cached populations."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from limb_training.config import file_hash
from limb_training.dataset import CachedMotionDataset, load_stats
from limb_training.geometry import rotation_6d_to_matrix, forward_kinematics, angular_error_degrees
from limb_training.models import LimbAutoencoder


@torch.no_grad()
def sample_metrics(predicted, batch, parents, parts, fps, weights, toes):
    target = batch["motion"]
    pm, tm = rotation_6d_to_matrix(predicted), rotation_6d_to_matrix(target)
    pp = forward_kinematics(pm, batch["offsets"], parents)
    tp = forward_kinematics(tm, batch["offsets"], parents)
    pv, tv = (pp[:, 1:] - pp[:, :-1]) * fps, (tp[:, 1:] - tp[:, :-1]) * fps
    angle = angular_error_degrees(pm, tm)
    position = (pp - tp).norm(dim=-1)
    velocity = (pv - tv).norm(dim=-1)
    fields = {}
    components = {name: [] for name in weights}
    for name, part in parts.items():
        ids = part["output_indices"]
        fields[name + "_angle_deg"] = angle[:, :, ids].mean((1, 2))
        fields[name + "_position_m"] = position[:, :, ids].mean((1, 2))
        fields[name + "_velocity_error_m_s"] = velocity[:, :, ids].mean((1, 2))
        components["rotation"].append((pm[:, :, ids] - tm[:, :, ids]).square().mean((1, 2, 3, 4)))
        components["feature"].append((predicted[:, :, ids] - target[:, :, ids]).square().mean((1, 2, 3)))
        components["position"].append((pp[:, :, ids] - tp[:, :, ids]).abs().mean((1, 2, 3)))
        components["velocity"].append((pv[:, :, ids] - tv[:, :, ids]).abs().mean((1, 2, 3)))
    fields["loss"] = sum(torch.stack(components[name]).mean(0) * weights[name] for name in components)
    # Contact is a GT-conditioned diagnostic, not measured contact ground truth.
    root = batch["root_translation"]
    root_v = (root[:, 1:] - root[:, :-1]) * fps
    true_v, pred_v = tv[:, :, toes] + root_v[:, :, None], pv[:, :, toes] + root_v[:, :, None]
    height = tp[:, :, toes, 1] + root[:, :, None, 1]
    floor = height.flatten(1).amin(1)[:, None, None]
    contact = (true_v.norm(dim=-1) < 0.05) & (height[:, 1:] < floor + 0.03) & (height[:, :-1] < floor + 0.03)
    fields["contact_steps"] = contact.sum((1, 2)).float()
    fields["pred_contact_horizontal_speed_sum"] = (pred_v[..., [0, 2]].norm(dim=-1) * contact).sum((1, 2))
    fields["true_contact_horizontal_speed_sum"] = (true_v[..., [0, 2]].norm(dim=-1) * contact).sum((1, 2))
    if not all(torch.isfinite(value).all() for value in fields.values()):
        raise ValueError("Nonfinite evaluation metric")
    return fields


class Totals:
    def __init__(self):
        self.count = 0
        self.sums = defaultdict(float)

    def add(self, values):
        self.count += 1
        for key, value in values.items():
            self.sums[key] += value

    def report(self):
        result = {key: value / self.count for key, value in self.sums.items()
                  if key not in ("contact_steps", "pred_contact_horizontal_speed_sum", "true_contact_horizontal_speed_sum")}
        contact = self.sums["contact_steps"]
        result.update(windows=self.count, contact_steps=int(contact),
                      predicted_contact_slide_m_s=self.sums["pred_contact_horizontal_speed_sum"] / contact if contact else None,
                      original_contact_slide_m_s=self.sums["true_contact_horizontal_speed_sum"] / contact if contact else None)
        return result


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def audit_source_hashes(datasets):
    hashes = {}
    for split, data in datasets.items():
        hashes[split] = {json.loads((Path(row["cache_directory"]) / "metadata.json").read_text())["source_sha256"]
                         for row in data.rows}
    for split, values in hashes.items():
        for other, other_values in hashes.items():
            if other != split and values & other_values:
                raise ValueError(f"Identical source motion hash across {split}/{other}")
    return {"cross_split_source_motion_sha256_overlap": False,
            "unique_source_hashes": {key: len(values) for key, values in hashes.items()},
            "scope": "Source BVH SHA-256 retained by preprocessing; original large BVHs are not rehashed in this audit."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/limb_reconstruction/evaluation"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    torch.set_num_threads(4)
    checkpoint_hash = file_hash(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["smoke_run"]:
        raise ValueError("Use a full-run checkpoint for final evaluation")
    config = checkpoint["config"]
    root = Path(checkpoint["cache_root"])
    if file_hash(root / "train_stats.npz") != checkpoint["stats_sha256"] or file_hash(root / "beat_train.jsonl") != checkpoint["train_index_sha256"]:
        raise ValueError("Cache/statistics do not match checkpoint")
    model = LimbAutoencoder(checkpoint["body_parts"], load_stats(root), config["training"]["limb_channels"])
    model.load_state_dict(checkpoint["model"])
    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
        raise ValueError("Nonfinite checkpoint")
    device = torch.device(args.device)
    model.to(device).eval()
    motion = config["motion"]
    parts, parents = checkpoint["body_parts"]["parts"], checkpoint["parents"]
    # Skeleton topology is fixed by the checkpoint part definition/cache provenance.
    skeleton = json.loads(Path(config["skeleton"]).read_text())
    names = [joint["name"] for joint in skeleton["joints"]]
    if [joint["parent"] for joint in skeleton["joints"]] != parents:
        raise ValueError("Skeleton differs from checkpoint")
    toes = [names.index("LeftToeBase"), names.index("RightToeBase")]
    datasets = {split: CachedMotionDataset(root, split, motion["window_frames"], motion["stride_frames"])
                for split in ("beat_test", "beat_validation", "beat_train")}
    for split, data in datasets.items():
        cache_report = json.loads((root / (split + ".report.json")).read_text())
        if cache_report["target_fps"] != motion["target_fps"] or cache_report["unit_scale"] != motion["source_units_to_metres"]:
            raise ValueError("Cache preprocessing mismatch")
        for other, other_data in datasets.items():
            if split == other:
                continue
            for key in ("speaker_id", "recording_id", "motion_path", "audio_path"):
                if {row[key] for row in data.rows} & {row[key] for row in other_data.rows}:
                    raise ValueError(f"Split leakage: {split}/{other}/{key}")
    args.output.mkdir(parents=True, exist_ok=True)
    source_audit = audit_source_hashes(datasets)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "checkpoint": str(args.checkpoint.resolve()),
              "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": checkpoint["epoch"] + 1,
              "device": str(device), "precision": "float32", "overlap_blending": False,
              "window_frames": motion["window_frames"], "stride_frames": motion["stride_frames"],
              "split_speaker_and_recording_disjoint": True, "normalization_fit_split": "beat_train",
              "protocol": "All complete non-overlapping cached windows; average each window equally. Incomplete tails excluded. Frozen final epoch checkpoint; test results do not select a checkpoint.",
              "baseline": "Constant training-set mean 6D pose; input root translation preserved in both models.",
              "contact_proxy": "ToeBase joints; original speed <0.05 m/s and height <0.03 m above minimum GT toe height within each window at both adjacent frames; Y-up, XZ horizontal. Contact-weighted horizontal speed, not annotated foot contact. No cross-window transitions.",
              "root_translation": "copied, not predicted; position/velocity errors are root-relative",
              "source_hash_audit": source_audit, "splits": {}}
    started = time.monotonic()
    with torch.inference_mode():
        for split, data in datasets.items():
            total, baseline_total = Totals(), Totals()
            by_record, by_speaker = defaultdict(Totals), defaultdict(Totals)
            loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0)
            for index, batch in enumerate(loader):
                recordings = batch["recording"].tolist()
                batch = {name: value.to(device) for name, value in batch.items()}
                predicted = model(batch["motion"], batch["root_velocity"])
                baseline = model.rotations_6d_mean[None, None].expand_as(predicted)
                measured = sample_metrics(predicted, batch, parents, parts, motion["target_fps"], config["training"]["loss_weights"], toes)
                reference = sample_metrics(baseline, batch, parents, parts, motion["target_fps"], config["training"]["loss_weights"], toes)
                keys = list(measured)
                measured = torch.stack([measured[key] for key in keys], 1).cpu().tolist()
                reference = torch.stack([reference[key] for key in keys], 1).cpu().tolist()
                for recording, values, reference_values in zip(recordings, measured, reference):
                    values = dict(zip(keys, values))
                    total.add(values)
                    baseline_total.add(dict(zip(keys, reference_values)))
                    by_record[recording].add(values)
                    by_speaker[data.rows[recording]["speaker_id"]].add(values)
                if index % 100 == 0 or index + 1 == len(loader):
                    progress = {"split": split, "windows_done": total.count, "windows_total": len(data),
                                "elapsed_seconds": round(time.monotonic() - started, 1)}
                    write_json(args.output / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
            recordings_report = []
            for recording, totals in sorted(by_record.items()):
                row = data.rows[recording]
                recordings_report.append({"recording_id": row["recording_id"], "speaker_id": row["speaker_id"],
                                          "first_window_index": data.ends[recording - 1] if recording else 0,
                                          **totals.report()})
            result = {"recordings": len(by_record), "index_sha256": file_hash(root / (split + ".jsonl")),
                      "model": total.report(), "mean_pose_baseline": baseline_total.report(),
                      "by_speaker": {key: value.report() for key, value in by_speaker.items()},
                      "by_recording": recordings_report}
            report["splits"][split] = result
            write_json(args.output / (split + ".json"), result)
            write_json(args.output / "evaluation.json", report)
            data.close()
    if checkpoint_hash != file_hash(args.checkpoint):
        raise ValueError("Checkpoint changed during evaluation")
    report.update(complete=True, elapsed_seconds=time.monotonic() - started)
    write_json(args.output / "evaluation.json", report)
    print(json.dumps({"complete": True, "losses": {key: value["model"]["loss"] for key, value in report["splits"].items()}}), flush=True)


if __name__ == "__main__":
    main()
