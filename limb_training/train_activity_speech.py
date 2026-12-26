"""Fit audio-only wrist activity and intensity heads over a frozen latent generator."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.speech_metrics import ACTIVE_SPEED, _rig
from limb_training.speech_pairs import FPS, JOINTS
from limb_training.train_direct_speech import (SEED, WINDOW, MARGIN, read_pairs, window_starts,
                                                smooth, wrists, network)
from limb_training.train_latent_speech import LatentSpeech, load as load_latent


RUN = PROJECT_ROOT / "runs/activity_speech"
LATENT = PROJECT_ROOT / "runs/latent_speech/multiscale/best.pt"
VERSION = "wrist_activity_v1"


class ActivitySpeech(nn.Module):
    def __init__(self, latent, hold=False):
        super().__init__()
        self.hold = hold
        self.latent = latent.eval().requires_grad_(False)
        self.head = network(2)
        self.register_buffer("threshold", torch.tensor(0.))
        self.register_buffer("gain", torch.tensor(1.))

    def decode(self, codes, scores, threshold=None, gain=None):
        # A balanced logit near zero indicates neutral evidence. Smooth before
        # turning low-activity regions toward the training latent mean (z=0).
        threshold = self.threshold if threshold is None else threshold
        gain = self.gain if gain is None else gain
        evidence = smooth(scores[:, :1])
        intensity = smooth(scores[:, 1:2]).clamp(-1.5, 1.5)
        gate = torch.sigmoid(5 * (evidence - threshold))
        if self.hold:
            # Slow changes to the current latent pose during predicted pauses.
            # Each step updates a fraction of the prior state toward the new
            # code. Unroll a bounded history so long clips stay vectorized.
            update = (.02 + .90 * gate.square())
            target = codes * (.95 + .20 * smooth(intensity).tanh()) * gain
            state = F.avg_pool1d(F.pad(target, (8, 8), mode="replicate"), 17, stride=1)
            for _ in range(16):
                previous = torch.cat((state[:, :, :1], state[:, :, :-1]), dim=2)
                state = previous + update * (target - previous)
            return self.latent.decode(state)
        amplitude = smooth(smooth(gate * (.85 + .35 * intensity.tanh()))) * gain
        return self.latent.decode(codes * amplitude)

    def forward(self, audio):
        return self.decode(self.latent.audio(audio), self.head(audio))


def target_speed(motion, bones):
    # No interval crosses an utterance boundary. For training crops the first
    # and last MARGIN frames are context only.
    p = wrists(motion.transpose(1, 2), bones)
    return p.diff(dim=1).norm(dim=2).mean(dim=2) * FPS


def labels(data, bones, device):
    seq = torch.from_numpy(data["motion"]).to(device)
    # Include interval endpoints only within each recording, using a padded
    # duplicate at index 0 that is never in a training loss or class count.
    targets = torch.zeros(len(seq), device=device)
    valid = torch.ones(len(seq), dtype=torch.bool, device=device)
    starts = torch.from_numpy(np.cumsum(data["lengths"]) - data["lengths"]).to(device)
    valid[starts] = False
    for i in range(1, len(seq), 16384):
        stop = min(i + 16384, len(seq))
        targets[i:stop] = target_speed(seq[None, i-1:stop], bones)[0]
    targets[starts] = targets[starts + 1]
    f = (targets[valid] > ACTIVE_SPEED).float().mean()
    return targets, float(f)


def losses(outputs, speed, weight):
    active = (speed > ACTIVE_SPEED).float()
    bce = F.binary_cross_entropy_with_logits(outputs[:, 0], active, pos_weight=weight)
    # Robust speed target, anchored at 0.2 m/s, retaining near-static samples.
    intensity = F.smooth_l1_loss(outputs[:, 1], torch.log((speed + .05) / .25))
    return bce + .3 * intensity


def pooled(scores, real):
    actual = real > ACTIVE_SPEED
    pred = scores > ACTIVE_SPEED
    tp = (pred & actual).sum().float()
    tn = (~pred & ~actual).sum().float()
    pa = actual.sum()
    pn = (~actual).sum()
    return (.5 * (tp / pa + tn / pn), 2 * tn / (pn + (~pred).sum()), pred.float().mean())


@torch.no_grad()
def validate_head(head, audio, speeds, lens, weight):
    head.eval()
    pred, real = [], []
    for a, v in zip(audio.split(lens), speeds.split(lens)):
        pred.append(head(a.T[None])[0, :, 1:])
        real.append(v[1:])
    x, y = torch.cat(pred, dim=1), torch.cat(real)
    bce = losses(x[None], y[None], weight)
    acc, f1, rate = pooled((x[0] > 0).float(), y)
    return dict(loss=float(bce), balanced_accuracy=float(acc), pause_f1=float(f1), active=float(rate))


def configure(net, x, validation, bones):
    # Select the mapping using actual decoded VALIDATION motion. Avoid judging
    # the model by internal classification alone. No motion at inference.
    net.eval()
    lengths = validation["lengths"].tolist()
    truths = torch.from_numpy(validation["motion"]).to(bones.device).split(lengths)
    signals = []
    for audio, gt in zip(x.split(lengths), truths):
        a = audio.T[None]
        signals.append((net.latent.audio(a), net.head(a), target_speed(gt[None], bones)[0]))
    stats = []
    grid = [(t, g) for t in (-.65, -.45, -.25, -.05, .15) for g in (.85, 1.05, 1.25, 1.45)]
    cut, scale = torch.tensor(grid, device=x.device).T[:, :, None, None]
    aligned, reference, correlations, ratios, errors = [], [], [], [], []
    for z, s, true in signals:
        out = smooth(net.decode(z, s, cut, scale)).transpose(1, 2)
        pred = target_speed(out * net.latent.ys + net.latent.ym, bones)
        real = true.expand_as(pred)
        aligned.append(pred)
        reference.append(real)
        trace = F.avg_pool1d(torch.stack([pred, real]), 9, 3)
        a, b = trace - trace.mean(2, keepdim=True)
        correlations.append(F.cosine_similarity(a, b, dim=1))
        ratios.append(pred.mean(1) / real.mean(1).clamp_min(.001))
        errors.append(((pred > ACTIVE_SPEED).float().mean(1) - (real > ACTIVE_SPEED).float().mean(1)).abs())
    p, r = torch.cat(aligned, dim=1), torch.cat(reference, dim=1)
    for i, (t, g) in enumerate(grid):
        acc, f1, rate = map(float, pooled(p[i], r[i]))
        corr, ratio, error = [float(torch.stack(field).median(0).values[i])
                              for field in (correlations, ratios, errors)]
        score = acc + .45 * f1 + .6 * corr - .65 * error - .18 * abs(np.log(max(.01, ratio)))
        stats.append(dict(threshold=t, gain=g, score=float(score), balanced_accuracy=acc,
                          pause_f1=f1, pooled_active=rate, timing_proxy=corr,
                          speed_ratio=ratio, median_abs_activity_error=error))
    return stats


def train(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = True
    latent, source = load_latent(args.latent)
    net = ActivitySpeech(latent, args.hold).to(device)
    data, val = read_pairs("train"), read_pairs("validation")
    for split, d in (("train", data), ("validation", val)):
        if (source["settings"][split + "_manifest"] != str(d["manifest"])
                or source["settings"]["features"] != str(d["features"])):
            raise ValueError("Speech pairs and latent checkpoint differ")
    bones = _rig()[1].float().to(device)
    xm, xs = [source[k].to(device) for k in ("xm", "xs")]
    x, vx = [(torch.from_numpy(d["speech"]).to(device) - xm) / xs for d in (data, val)]
    v, fraction = labels(data, bones, device)
    vv, _ = labels(val, bones, device)
    weight = torch.tensor((1 - fraction) / fraction, device=device)
    starts = torch.from_numpy(window_starts(data["lengths"])).to(device)
    offset = torch.arange(WINDOW, device=device)
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    settings = {**source["settings"], "architecture": VERSION, "hold": args.hold,
                "latent": file_hash(args.latent),
                "latent_epoch": source["validation"]["epoch"], "epochs": args.epochs,
                "batch_size": args.batch_size, "active_speed": ACTIVE_SPEED,
                "training_active_fraction": fraction, "positive_weight": float(weight),
                "parameters": sum(p.numel() for p in net.head.parameters()),
                "frozen_parameters": sum(p.numel() for p in latent.parameters())}
    opt = torch.optim.AdamW(net.head.parameters(), lr=.0015, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00015)
    batches = int(np.ceil(len(x) / (args.batch_size * (WINDOW - 2 * MARGIN))))
    best, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        net.head.train()
        total = torch.zeros((), device=device)
        for _ in range(batches):
            indices = starts[torch.randint(len(starts), (args.batch_size,), device=device)][:, None] + offset
            scores = net.head(x[indices].transpose(1, 2))
            loss = losses(scores[:, :, MARGIN:-MARGIN], v[indices[:, MARGIN:-MARGIN]], weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        schedule.step()
        result = validate_head(net.head, vx, vv, val["lengths"].tolist(), weight)
        result.update(epoch=epoch, training_loss=float(total / batches))
        print(json.dumps(result), flush=True)
        history.append(result)
        if result["loss"] < best:
            best = result["loss"]
            best_state = {k: value.detach().cpu().clone() for k, value in net.head.state_dict().items()}
            selection = result.copy()
        (out / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
    net.head.load_state_dict(best_state)
    with torch.inference_mode():
        grid = configure(net, vx, val, bones)
        chosen = max(grid, key=lambda r: r["score"])
        net.threshold.fill_(chosen["threshold"])
        net.gain.fill_(chosen["gain"])
    (out / "validation_grid.json").write_text(json.dumps(grid, indent=2, allow_nan=False))
    print("Selected", selection["epoch"], chosen, flush=True)
    torch.save(dict(model=net.state_dict(), settings=settings, validation={**selection, "gate": chosen},
                    **{k: source[k] for k in ("xm", "xs", "ym", "ys")}), out / "checkpoint.tmp")
    (out / "checkpoint.tmp").replace(out / "best.pt")


def load(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    cfg, state = c["settings"], c["model"]
    if (cfg["architecture"] != VERSION or cfg["features"] != file_hash(Path(__file__).with_name("speech_features.py"))
            or cfg["joints"] != JOINTS or cfg["fps"] != FPS or cfg["active_speed"] != ACTIVE_SPEED):
        raise ValueError("Incompatible activity checkpoint")
    latent = LatentSpeech(cfg["parts"], state["latent.zm"], state["latent.zs"], c["ym"], c["ys"])
    net = ActivitySpeech(latent, cfg.get("hold", False))
    net.load_state_dict(state)
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("Invalid activity weights")
    return net.eval(), c


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent", type=Path, default=LATENT)
    parser.add_argument("--run-dir", type=Path, default=RUN / "gated")
    parser.add_argument("--epochs", default=15, type=int)
    parser.add_argument("--batch-size", default=96, type=int)
    parser.add_argument("--hold", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.run_dir / "best.pt").exists():
        parser.error("Choose positive training parameters and a fresh output directory")
    train(args)
