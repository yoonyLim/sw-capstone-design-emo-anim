"""Train and evaluate the first label-controlled motion experiment."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from limb_training.conditioned import ConditionedMotion, EmotionProbe, load_baseline
from limb_training.conditioned_data import EMOTIONS, VerifiedMotionDataset, balanced_sampler, scripted_indices, stratified_indices
from limb_training.config import file_hash
from limb_training.geometry import angular_error_degrees, rotation_6d_to_matrix
from limb_training.losses import reconstruction_loss
from limb_training.train import to_device


def save_checkpoint(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def evaluation_loader(dataset, per_emotion, batch_size, seed, scripted_only):
    indices = stratified_indices(dataset, per_emotion, seed, scripted_only=scripted_only)
    return DataLoader(Subset(dataset, indices), batch_size=batch_size)


def require_disjoint(*datasets):
    for key in ("speaker_id", "recording_id", "motion_path", "audio_path"):
        seen = set()
        for dataset in datasets:
            members = {row[key] for row in dataset.rows}
            if seen & members:
                raise ValueError(f"Motion emotion splits overlap on {key}")
            seen.update(members)


def class_scores(confusion):
    totals = confusion.sum(1)
    present = totals > 0
    recalls = confusion.diag()[present].float() / totals[present]
    return {"balanced_accuracy": recalls.mean().item(),
            "support": dict(zip(EMOTIONS, totals.tolist())),
            "recall": {name: float(confusion[i, i] / totals[i]) for i, name in enumerate(EMOTIONS) if totals[i]},
            "confusion": confusion.tolist()}


@torch.no_grad()
def score_probe(probe, loader, device, baseline=None):
    probe.eval()
    confusion = torch.zeros(len(EMOTIONS), len(EMOTIONS), dtype=torch.long)
    for batch in loader:
        batch = to_device(batch, device)
        motion = batch["motion"]
        if baseline is not None:
            motion = baseline(motion, batch["root_velocity"])
        predicted = probe(motion).argmax(1)
        ids = batch["emotion"] * len(EMOTIONS) + predicted
        confusion += ids.bincount(minlength=confusion.numel()).cpu().view_as(confusion)
    return class_scores(confusion)


def fit_probe(probe, train, val, args, device, audit):
    tag = "audit" if audit else "guidance"
    optimizer = torch.optim.AdamW(probe.parameters(), lr=0.001)
    best = -1.0
    for epoch in range(args.probe_epochs):
        probe.train()
        loader = DataLoader(train, batch_size=args.batch_size,
                            sampler=balanced_sampler(train, args.probe_samples, 2200 + epoch + 50 * audit,
                                                     scripted_only=args.scripted_only))
        for batch in loader:
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(probe(batch["motion"]), batch["emotion"])
            loss.backward()
            optimizer.step()
        score = score_probe(probe, val, device)["balanced_accuracy"]
        print(f"{tag} probe epoch={epoch + 1}/{args.probe_epochs} validation_balanced_accuracy={score:.4f}", flush=True)
        if score > best:
            best = score
            save_checkpoint(probe.state_dict(), args.run_dir / f"{tag}_probe.pt")
    probe.load_state_dict(torch.load(args.run_dir / f"{tag}_probe.pt", map_location=device, weights_only=True))
    return probe.eval().requires_grad_(False)


def target_emotions(labels, generator):
    additions = torch.randint(1, len(EMOTIONS), labels.shape, generator=generator)
    return (labels + additions.to(labels.device)) % len(EMOTIONS)


@torch.no_grad()
def score_transfer(model, probes, loader, device):
    model.eval()
    count, part_angles = 0, Counter()
    target_support = torch.zeros(len(EMOTIONS), dtype=torch.long)
    totals = {name: torch.zeros((4, len(EMOTIONS)), dtype=torch.float64) for name in probes}
    target_generator = torch.Generator().manual_seed(118)
    for batch in loader:
        batch = to_device(batch, device)
        source = batch["emotion"]
        target = target_emotions(source, target_generator)
        base = model.reconstruct(batch["motion"], batch["root_velocity"])
        moved = model.apply_to_baseline(base, source, target)
        if not torch.isfinite(moved).all():
            raise ValueError("Emotion adapter produced nonfinite predictions")
        angle = angular_error_degrees(rotation_6d_to_matrix(moved), rotation_6d_to_matrix(base))
        count += len(source)
        for name in model.adapters:
            ids = getattr(model.baseline, name + "_outputs")
            part_angles[name] += angle.index_select(2, ids).mean((1, 2)).sum().item()
        target_index = target.cpu()
        target_support += target_index.bincount(minlength=len(EMOTIONS))
        for name, probe in probes.items():
            orig = probe(base).softmax(1)
            after = probe(moved).softmax(1)
            orig_p = orig.gather(1, target[:, None]).squeeze(1)
            after_p = after.gather(1, target[:, None]).squeeze(1)
            wrong_p = (after.sum(1) - after.gather(1, source[:, None]).squeeze(1) - after_p) / (len(EMOTIONS) - 2)
            values = torch.stack(((orig.argmax(1) == target).float(), (after.argmax(1) == target).float(),
                                  after_p - orig_p, after_p - wrong_p))
            totals[name].index_add_(1, target_index, values.cpu().double())
    present = target_support > 0
    scores = {}
    for name, total in totals.items():
        per_target = total[:, present] / target_support[present]
        before, after, gain, specificity = per_target.mean(1).tolist()
        scores[name] = {"unchanged_target_hit_macro": before, "conditioned_target_hit_macro": after,
                        "target_probability_gain_macro": gain, "requested_vs_other_wrong_class_probability": specificity,
                        "per_target_hit": {emotion: float(total[1, i] / target_support[i])
                                           for i, emotion in enumerate(EMOTIONS) if target_support[i]}}
    return {"windows": count, "target_support": dict(zip(EMOTIONS, target_support.tolist())),
            "mean_rotation_change_deg": {name: angle / count for name, angle in part_angles.items()},
            "probes": scores}


def fit_adapters(model, probes, train, val, args, device, base_info):
    optimizer = torch.optim.AdamW(model.adapters.parameters(), lr=0.001)
    best = -float("inf")
    parents = base_info["parents"]
    config = base_info["config"]
    fps = config["motion"]["target_fps"]
    weights = config["training"]["loss_weights"]
    save_fields = {"baseline_path": str(args.baseline.resolve()), "baseline_sha256": file_hash(args.baseline),
                   "taxonomy": EMOTIONS, "label_root": str(args.labels.resolve()),
                   "train_label_index_sha256": train.label_index_sha256,
                   "validation_label_index_sha256": val.dataset.dataset.label_index_sha256,
                   "smoke_run": args.smoke, "conditioning": "verified_emotion_id", "limit": model.limit,
                   "scripted_only": args.scripted_only, "context_windows": args.context_windows}
    for epoch in range(args.epochs):
        model.adapters.train()
        sums = Counter()
        loader = DataLoader(train, batch_size=args.batch_size,
                            sampler=balanced_sampler(train, args.samples, 3100 + epoch, scripted_only=args.scripted_only))
        target_generator = torch.Generator().manual_seed(4200 + epoch)
        for batch in loader:
            batch = to_device(batch, device)
            source = batch["emotion"]
            target = target_emotions(source, target_generator)
            base = model.reconstruct(batch["motion"], batch["root_velocity"])
            optimizer.zero_grad(set_to_none=True)
            moved = model.apply_to_baseline(base, source, target)
            geometry, _ = reconstruction_loss(moved, base, batch["offsets"], parents, model.baseline.parts, fps, weights)
            emotion = F.cross_entropy(probes["guidance"](moved), target)
            loss = emotion + 12.0 * geometry
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite adapter loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.adapters.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            for key, value in (("total", loss), ("geometry", geometry), ("emotion", emotion)):
                sums[key] += value.item() * len(source)
        scores = score_transfer(model, probes, val, device)
        guide = scores["probes"]["guidance"]
        mean_angle = sum(scores["mean_rotation_change_deg"].values()) / len(model.adapters)
        selection = guide["target_probability_gain_macro"] - 0.008 * mean_angle
        row = {"epoch": epoch + 1, "train_loss": {key: value / args.samples for key, value in sums.items()},
               "validation_selection_score": selection, "validation": scores}
        checkpoint = {**save_fields, "adapters": model.adapters.state_dict(), "epoch": epoch + 1}
        save_checkpoint(checkpoint, args.run_dir / "last.pt")
        if selection > best:
            best = selection
            save_checkpoint(checkpoint, args.run_dir / "best.pt")
        with (args.run_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"adapters epoch={epoch + 1}/{args.epochs} guide_target_hit={guide['conditioned_target_hit_macro']:.4f} "
              f"audit_target_hit={scores['probes']['audit']['conditioned_target_hit_macro']:.4f} "
              f"mean_change_deg={mean_angle:.2f}", flush=True)
    best_checkpoint = torch.load(args.run_dir / "best.pt", map_location=device, weights_only=True)
    model.adapters.load_state_dict(best_checkpoint["adapters"])
    return best_checkpoint["epoch"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/limb_reconstruction/last.pt"))
    parser.add_argument("--labels", type=Path, default=Path("manifests/emotion_audit"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--probe-epochs", type=int, default=10)
    parser.add_argument("--probe-samples", type=int, default=4096, help="Balanced training draws per probe epoch")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--samples", type=int, default=1536, help="Balanced training draws per adapter epoch")
    parser.add_argument("--eval-per-emotion", type=int, default=128)
    parser.add_argument("--scripted-only", action="store_true", help="Exclude conversational BEAT recordings in all splits")
    parser.add_argument("--major-joints", action="store_true", help="Exclude absolute root heading and finger joints from the probes")
    parser.add_argument("--context-windows", type=int, default=1, help="Adjacent frozen reconstruction windows for the probes")
    parser.add_argument("--smoke", action="store_true", help="Exercise the pipeline without looking at test outputs")
    args = parser.parse_args()
    if args.smoke:
        args.probe_epochs = args.epochs = 1
        args.probe_samples = args.samples = 32
        args.eval_per_emotion = 2
    if min(args.batch_size, args.probe_epochs, args.probe_samples, args.epochs, args.samples,
           args.eval_per_emotion, args.context_windows) < 1:
        parser.error("Training counts must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if any(args.run_dir.iterdir()):
        parser.error("Use an empty output directory for a new experiment")
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    start = time.monotonic()
    base, checkpoint = load_baseline(args.baseline, device)
    model = ConditionedMotion(base).to(device)
    config = checkpoint["config"]["motion"]
    model.baseline_window = config["window_frames"]
    dataset_args = (args.labels, config["window_frames"] * args.context_windows, config["stride_frames"] * args.context_windows)
    train = VerifiedMotionDataset(checkpoint["cache_root"], "beat_train", *dataset_args)
    validation = VerifiedMotionDataset(checkpoint["cache_root"], "beat_validation", *dataset_args)
    require_disjoint(train, validation)
    print(f"verified train_windows={len(train)} validation_windows={len(validation)} device={device}", flush=True)
    val_loader = evaluation_loader(validation, args.eval_per_emotion, args.batch_size, 221, args.scripted_only)
    probe_joints = None
    if args.major_joints:
        skeleton_path = Path(checkpoint["config"]["project_root"]) / checkpoint["config"]["skeleton"]
        skeleton = json.loads(skeleton_path.read_text(encoding="utf-8"))
        probe_joints = [i for i, joint in enumerate(skeleton["joints"])
                        if joint["name"] != "Hips" and not joint["name"].endswith("End")
                        and ("Hand" not in joint["name"] or joint["name"].endswith("Hand"))]
    probes = {name: fit_probe(EmotionProbe(base.joints, len(EMOTIONS), audit=is_audit, joint_indices=probe_joints).to(device),
                             train, val_loader, args, device, is_audit)
              for name, is_audit in (("guidance", False), ("audit", True))}
    validation_probes = {name: {"original": score_probe(probe, val_loader, device),
                                "reconstructed": score_probe(probe, val_loader, device, model.reconstruct)} for name, probe in probes.items()}
    report = {"smoke_run": args.smoke, "labels": list(EMOTIONS), "validation_probes": validation_probes,
              "train_eligible_windows": len(train), "validation_eligible_windows": len(validation),
              "probe_epochs": args.probe_epochs, "probe_draws_per_epoch": args.probe_samples,
              "adapter_epochs": args.epochs, "adapter_draws_per_epoch": args.samples,
              "evaluation_cap_per_source_emotion": args.eval_per_emotion,
              "conditioning": "verified explicit emotion IDs", "baseline": str(args.baseline.resolve()),
              "scripted_only": args.scripted_only, "probe_joint_indices": probe_joints,
              "context_frames": dataset_args[1], "context_seconds": dataset_args[1] / config["target_fps"],
              "scripted_train_windows": len(scripted_indices(train)),
              "seed": 2026, "device": str(device)}
    report_path = args.run_dir / "training_report.json"
    # Both probes must read real motion and reconstructions better than chance before transfer is attempted.
    probe_floor = 0.20
    if not args.smoke and min(score["balanced_accuracy"] for results in validation_probes.values()
                              for score in results.values()) < probe_floor:
        report["status"] = "stopped: a validation probe fell below the 0.20 balanced-accuracy gate"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(report["status"], flush=True)
        train.close()
        validation.close()
        return
    report["best_epoch"] = fit_adapters(model, probes, train, val_loader, args, device, checkpoint)
    report["validation_transfer"] = score_transfer(model, probes, val_loader, device)
    if not args.smoke:
        test = VerifiedMotionDataset(checkpoint["cache_root"], "beat_test", *dataset_args)
        require_disjoint(train, validation, test)
        test_loader = evaluation_loader(test, args.eval_per_emotion, args.batch_size, 222, args.scripted_only)
        report["test_evaluated_windows"] = len(test_loader.dataset)
        report["test_label_index_sha256"] = test.label_index_sha256
        report["test_eligible_windows"] = len(test)
        report["test_probes"] = {name: {"original": score_probe(probe, test_loader, device),
                                        "reconstructed": score_probe(probe, test_loader, device, model.reconstruct)} for name, probe in probes.items()}
        report["test_transfer"] = score_transfer(model, probes, test_loader, device)
        test.close()
    report["elapsed_seconds"] = time.monotonic() - start
    report["status"] = "finished"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    train.close()
    validation.close()
    print(f"Completed. Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
