import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
import torch
from torch.utils.data import DataLoader
from limb_training.config import read_config, resolve, file_hash
from limb_training.dataset import CachedMotionDataset, load_stats
from limb_training.models import LimbAutoencoder
from limb_training.losses import reconstruction_loss, reconstruction_metrics


def to_device(batch, device):
    return {name: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for name, value in batch.items()}


def optimizer_step(model, optimizer, scaler):
    """Skip an invalid AMP accumulation group without changing optimizer state."""
    scaler.unscale_(optimizer)
    old_scale = scaler.get_scale()
    try:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    except RuntimeError as error:
        if not scaler.is_enabled() or "non-finite" not in str(error):
            raise
        # Clipping raises before modifying gradients. Never pass this group to
        # optimizer.step. Public update(new_scale=...) also resets scaler state.
        scaler.update(new_scale=old_scale * scaler.get_backoff_factor())
        optimizer.zero_grad(set_to_none=True)
        return {"updated": False, "gradient_norm": "nonfinite", "scale_before": old_scale,
                "scale_after": scaler.get_scale()}
    scaler.step(optimizer)
    scaler.update()
    return {"updated": True, "gradient_norm": norm.item(), "scale_before": old_scale,
            "scale_after": scaler.get_scale()}


@torch.no_grad()
def validate(model, loader, device, parents, parts, fps, weights, limit=None):
    model.eval()
    total, metrics, samples = 0.0, {}, 0
    for index, batch in enumerate(loader):
        if limit is not None and index >= limit:
            break
        batch = to_device(batch, device)
        predicted = model(batch["motion"], batch["root_velocity"])
        loss, _ = reconstruction_loss(predicted, batch["motion"], batch["offsets"], parents, parts, fps, weights)
        current = reconstruction_metrics(predicted, batch["motion"], batch["offsets"], parents, parts)
        count = len(batch["motion"])
        total += loss.item() * count
        samples += count
        for name, value in current.items():
            metrics[name] = metrics.get(name, 0.0) + value * count
    if not samples:
        raise ValueError("Validation set has no batches")
    return {"loss": total / samples, **{name: value / samples for name, value in metrics.items()}}


def main():
    parser = argparse.ArgumentParser(description="Train stage-one five-part motion reconstruction")
    parser.add_argument("--config", default="configs/limb_setup.json")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--accumulation-steps", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--precision", choices=("float16", "float32"), help="Override convolution precision; float32 disables AMP")
    parser.add_argument("--smoke-steps", type=int, help="Short pipeline check; allows debug caches and only two validation batches")
    args = parser.parse_args()
    config = read_config(args.config)
    settings = config["training"]
    if args.precision:
        settings["mixed_precision"] = args.precision
    if settings["initial_phase"] != "limb_reconstruction":
        parser.error("This entry point supports reconstruction only")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; activate the emo-anim environment or use --device cpu")
    if args.smoke_steps is not None and args.smoke_steps < 1:
        parser.error("smoke steps must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    root = (args.cache_root or resolve(config, "cache_root")).resolve()
    run = args.run_dir or resolve(config, "run_root") / ("limb_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    run.mkdir(parents=True, exist_ok=True)
    skeleton = json.loads(resolve(config, "skeleton").read_text())
    mapping = json.loads(resolve(config, "body_parts").read_text())
    if mapping["topology_signature"] != skeleton["topology_signature"]:
        raise ValueError("Skeleton/part mapping mismatch")
    parents = [j["parent"] for j in skeleton["joints"]]
    motion_settings = config["motion"]
    train_data = CachedMotionDataset(root, "beat_train", motion_settings["window_frames"], motion_settings["stride_frames"], allow_partial=bool(args.smoke_steps))
    val_data = CachedMotionDataset(root, "beat_validation", motion_settings["window_frames"], motion_settings["stride_frames"], allow_partial=bool(args.smoke_steps))
    for split in ("beat_train", "beat_validation"):
        cache_report = json.loads((root / (split + ".report.json")).read_text())
        if cache_report["target_fps"] != motion_settings["target_fps"] or cache_report["unit_scale"] != motion_settings["source_units_to_metres"]:
            raise ValueError("Cache FPS/units do not match the training configuration")
    train_loader = DataLoader(train_data, batch_size=settings["microbatch"], shuffle=True,
                              num_workers=settings["num_workers"], pin_memory=device.type == "cuda", drop_last=False)
    val_loader = DataLoader(val_data, batch_size=settings["microbatch"], shuffle=False,
                            num_workers=0, pin_memory=device.type == "cuda")
    model = LimbAutoencoder(mapping, load_stats(root), settings["limb_channels"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=1e-4)
    use_amp = device.type == "cuda" and settings["mixed_precision"] == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=1024)
    accumulation = args.accumulation_steps or settings["accumulation_steps"]
    if accumulation < 1:
        parser.error("accumulation steps must be positive")
    stats_hash = file_hash(root / "train_stats.npz")
    index_hash = file_hash(root / "beat_train.jsonl")
    start_epoch, seen, updates, skipped_updates = 0, 0, 0, 0
    consecutive_skips = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint["stats_sha256"] != stats_hash or checkpoint["train_index_sha256"] != index_hash:
            raise ValueError("Resume cache/statistics differ from checkpoint")
        if checkpoint["config"]["training"]["limb_channels"] != settings["limb_channels"] or checkpoint["body_parts"] != mapping:
            raise ValueError("Resume architecture/part definitions differ")
        if checkpoint["config"]["motion"] != config["motion"]:
            raise ValueError("Resume preprocessing/window settings differ")
        if checkpoint["smoke_run"]:
            raise ValueError("Smoke checkpoints are checks only; start a full run with full caches")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, seen, updates = checkpoint["epoch"] + 1, checkpoint["batches_seen"], checkpoint["optimizer_updates"]
        skipped_updates = checkpoint.get("skipped_updates", 0)
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        random.setstate(checkpoint["python_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
    epochs = args.epochs or settings["epochs"]
    if args.smoke_steps:
        epochs = (args.smoke_steps + len(train_loader) - 1) // len(train_loader)
    if epochs <= start_epoch:
        parser.error("Requested epochs must exceed the completed checkpoint epoch")
    print(f"Starting {'resumed' if args.resume else 'new'} training: epoch={start_epoch + 1}/{epochs} "
          f"device={device} amp={use_amp} scale={scaler.get_scale()}; validating checkpoint first", flush=True)
    baseline = validate(model, val_loader, device, parents, mapping["parts"], motion_settings["target_fps"], settings["loss_weights"], 2 if args.smoke_steps else None)
    print(f"initial_validation_loss={baseline['loss']:.5f}; starting training batches", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    history = []
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss, epoch_samples = 0., 0
        epoch_skips = 0
        for index, batch in enumerate(train_loader):
            if index % accumulation == 0:
                optimizer.zero_grad(set_to_none=True)
                group_windows = []
                group_size = min(accumulation, len(train_loader) - index)
                if args.smoke_steps:
                    group_size = min(group_size, args.smoke_steps - seen)
                group_samples = min(group_size * settings["microbatch"], len(train_data) - index * settings["microbatch"])
            group_windows.extend({"recording_id": train_data.rows[int(recording)]["recording_id"],
                                  "start_frame": int(start)}
                                 for recording, start in zip(batch["recording"], batch["start_frame"]))
            batch = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                predicted = model(batch["motion"], batch["root_velocity"])
            loss, components = reconstruction_loss(predicted, batch["motion"], batch["offsets"], parents, mapping["parts"], motion_settings["target_fps"], settings["loss_weights"])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite reconstruction loss")
            scaler.scale(loss * len(batch["motion"]) / group_samples).backward()
            seen += 1
            epoch_loss += loss.item() * len(batch["motion"])
            epoch_samples += len(batch["motion"])
            end = (index + 1) % accumulation == 0 or index + 1 == len(train_loader) or (args.smoke_steps and seen >= args.smoke_steps)
            if end:
                step = optimizer_step(model, optimizer, scaler)
                if step["updated"]:
                    updates += 1
                    consecutive_skips = 0
                else:
                    skipped_updates += 1
                    epoch_skips += 1
                    consecutive_skips += 1
                    event = {"epoch": epoch + 1, "batch": seen, **step, "windows": group_windows,
                             "skipped_updates": skipped_updates, "consecutive_skips": consecutive_skips}
                    with (run / "amp_events.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(event) + "\n")
                    print(f"AMP overflow: skipped group at batch={seen}; scale={step['scale_before']} -> {step['scale_after']}", flush=True)
                    if consecutive_skips >= 8:
                        raise RuntimeError("Eight consecutive nonfinite gradient groups; inspect amp_events.jsonl or resume with --precision float32")
            if seen % 10 == 0 or end and args.smoke_steps:
                print(f"epoch={epoch + 1} batch={seen} updates={updates} loss={loss.item():.5f}", flush=True)
            if args.smoke_steps and seen >= args.smoke_steps:
                break
        validation = validate(model, val_loader, device, parents, mapping["parts"], motion_settings["target_fps"], settings["loss_weights"], 2 if args.smoke_steps else None)
        row = {"epoch": epoch + 1, "train_loss": epoch_loss / epoch_samples, "validation": validation,
               "skipped_updates": epoch_skips, "amp_scale": scaler.get_scale()}
        history.append(row)
        with (run / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                      "config": config, "body_parts": mapping, "parents": parents,
                      "epoch": epoch, "batches_seen": seen, "optimizer_updates": updates,
                      "skipped_updates": skipped_updates,
                      "stats_sha256": stats_hash, "train_index_sha256": index_hash,
                      "smoke_run": bool(args.smoke_steps), "cache_root": str(root),
                      "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        torch.save(checkpoint, run / "last.tmp")
        (run / "last.tmp").replace(run / "last.pt")
        print(f"epoch={epoch + 1} validation_loss={validation['loss']:.5f}", flush=True)
        if args.smoke_steps and seen >= args.smoke_steps:
            break
    report = {"phase": "limb_reconstruction", "smoke_run": bool(args.smoke_steps),
              "parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
              "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "microbatch": settings["microbatch"], "accumulation_steps": accumulation,
              "window_frames": motion_settings["window_frames"], "amp": use_amp,
              "elapsed_seconds": time.monotonic() - started, "batches_seen": seen,
              "optimizer_updates": updates, "initial_validation": baseline,
              "skipped_updates": skipped_updates,
              "final_validation": history[-1]["validation"],
              "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
              "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else 0,
              "root_translation": "preserved from input, not predicted", "emotion_conditioning": False,
              "cache_root": str(root), "checkpoint": str((run / "last.pt").resolve())}
    (run / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
