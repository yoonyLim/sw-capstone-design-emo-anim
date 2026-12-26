"""Train standalone 15 Hz activity logits and log speed for the matched Direct cohort."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from limb_training.config import PROJECT_ROOT, file_hash, read_config, read_jsonl, resolve
from limb_training.speech_metrics import ACTIVE_SPEED, _rig
from limb_training.speech_pairs import FPS, JOINTS, RUN
from limb_training.train_activity_speech import labels, losses, validate_head
from limb_training.train_direct_speech import LAYERS, MARGIN, WINDOW, network, standardize, window_starts
from limb_training.train_emotional_direct import DEFAULT_DIR, ROOT, matched


OUT = PROJECT_ROOT / "runs/separated"
VERSION = "separate_activity_v1"
SPLITS = ("train", "validation")


def cohort():
    # Verify the two fitting cohorts against the matched Direct experiment.
    # Only the split fingerprints are used. No weights are transferred.
    settings = torch.load(ROOT / "audio/best.pt", map_location="cpu", weights_only=True)["settings"]
    cache = resolve(read_config(), "cache_root")
    seen = {key: set() for key in ("recording_id", "speaker_id", "audio_path", "motion_path")}
    sets = []
    for split in SPLITS:
        path = DEFAULT_DIR / f"{split}.npz"
        index = cache / f"beat_{split}.jsonl"
        if (file_hash(path) != settings["condition_hashes"][split]
                or file_hash(index) != settings[split + "_manifest"]):
            raise ValueError(f"Updated data for {split}")
        rows = read_jsonl(index)
        for key, previous in seen.items():
            values = {row[key] for row in rows}
            if previous & values:
                raise ValueError(f"Overlapping {key} in {split}")
            previous.update(values)
        with np.load(path) as source:
            cuts = {k: source[k] for k in ("indices", "starts", "stops", "recordings", "speakers")}
        with np.load(RUN / f"{split}.npz") as archive:
            data = dict(archive)
        if (str(data["manifest"]) != settings[split + "_manifest"]
                or str(data["features"]) != file_hash(Path(__file__).with_name("speech_features.py"))
                or int(data["fps"]) != FPS or data["joints"].tolist() != JOINTS
                or data["recordings"].tolist() != [r["recording_id"] for r in rows]
                or data["speakers"].tolist() != [r["speaker_id"] for r in rows]):
            raise ValueError(f"Stale {split} speech archive")
        subset = matched(data, cuts)
        if min(subset["lengths"]) < 2:
            raise ValueError("A speed target requires at least two poses")
        sets.append(subset)
    return sets


def train(data, val, seed, out, device, epochs=15, batch_size=96):
    if (out / "best.pt").exists():
        raise FileExistsError(out / "best.pt")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    net = network(2).to(device)
    x, xm, xs = standardize(data, "speech", device)
    vx = (torch.from_numpy(val["speech"]).to(device) - xm) / xs
    bones = _rig()[1].float().to(device)
    speeds, fraction = labels(data, bones, device)
    vspeeds, _ = labels(val, bones, device)
    weight = torch.tensor((1 - fraction) / fraction, device=device)
    starts = torch.from_numpy(window_starts(data["lengths"])).to(device)
    offsets = torch.arange(WINDOW, device=device)
    config = dict(architecture=VERSION, seed=seed, epochs=epochs, batch_size=batch_size,
                  active_speed=ACTIVE_SPEED, training_active_fraction=fraction,
                  positive_weight=float(weight), layers=LAYERS, joints=JOINTS, fps=FPS,
                  features=str(data["features"]), device=str(device),
                  parameters=sum(p.numel() for p in net.parameters()),
                  condition_hashes={s: file_hash(DEFAULT_DIR / f"{s}.npz") for s in SPLITS})
    for split, rows in zip(SPLITS, (data, val)):
        config[split + "_manifest"] = str(rows["manifest"])
        config[split + "_recordings"] = len(rows["lengths"])
        config[split + "_speakers"] = sorted(set(rows["speakers"].tolist()))
        config[split + "_frames"] = len(rows["speech"])
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00015)
    batches = int(np.ceil(len(x) / (batch_size * (WINDOW - 2 * MARGIN))))
    best, history = None, []
    with (out / "training.log").open("w", encoding="utf-8") as log:
        def emit(item):
            line = json.dumps(item, allow_nan=False)
            print(line, flush=True)
            print(line, flush=True, file=log)
        emit(config)
        for epoch in range(1, epochs + 1):
            now = time.perf_counter()
            net.train()
            total = torch.zeros((), device=device)
            for _ in range(batches):
                indices = starts[torch.randint(len(starts), (batch_size,), device=device)][:, None] + offsets
                scores = net(x[indices].transpose(1, 2))
                loss = losses(scores[:, :, MARGIN:-MARGIN], speeds[indices[:, MARGIN:-MARGIN]], weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                total += loss.detach()
            schedule.step()
            result = validate_head(net, vx, vspeeds, val["lengths"].tolist(), weight)
            result.update(epoch=epoch, training_loss=float(total / batches), seconds=time.perf_counter() - now)
            emit(result)
            history.append(result)
            if best is None or result["loss"] < best["loss"]:
                best = result
                state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            (out / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        torch.save(dict(model=state, settings=config, validation=best, xm=xm.cpu(), xs=xs.cpu()),
                   out / "checkpoint.tmp")
        (out / "checkpoint.tmp").replace(out / "best.pt")
        emit({"seed": seed, "selected": best})


def load(path):
    """Return the raw [B,2,T] predictor and train-only normalization statistics."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["settings"]
    if (cfg["architecture"] != VERSION or cfg["layers"] != LAYERS or cfg["joints"] != JOINTS
            or cfg["features"] != file_hash(Path(__file__).with_name("speech_features.py"))
            or cfg["fps"] != FPS or cfg["active_speed"] != ACTIVE_SPEED
            or set(cfg["train_speakers"]) & set(cfg["validation_speakers"])
            or any(file_hash(DEFAULT_DIR / f"{s}.npz") != cfg["condition_hashes"][s] for s in SPLITS)):
        raise ValueError("Incompatible standalone activity checkpoint")
    net = network(2)
    net.load_state_dict(ck["model"])
    if (any(not torch.isfinite(t).all() for t in [ck["xm"], ck["xs"], *net.parameters()])
            or not (ck["xs"] > 0).all() or ck["xs"].shape != ck["xm"].shape
            or ck["xm"].shape != (net[0].in_channels,)):
        raise ValueError("Invalid standalone activity weights")
    return net.eval(), ck


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027])
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training, validation = cohort()
    for seed in args.seeds:
        train(training, validation, seed, args.output / str(seed) / "activity", device)
