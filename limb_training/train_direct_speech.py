"""Train a direct, audio-only temporal regressor for the BEAT upper body."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from limb_training.config import file_hash
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.speech_metrics import _rig
from limb_training.speech_features import FEATURES, FPS
from limb_training.speech_pairs import JOINTS, RUN, indices


LAYERS = ((5, 1), (5, 2), (5, 4), (5, 2), (3, 1), (3, 1), (1, 1))
WINDOW = 150
MARGIN = 24
SEED = 2026


def network(output_channels=len(JOINTS) * 6):
    modules = []
    channels = FEATURES
    for i, (width, dilation) in enumerate(LAYERS):
        final = i == len(LAYERS) - 1
        outputs = output_channels if final else 64
        modules.append(nn.Conv1d(channels, outputs, width, dilation=dilation,
                                 padding=dilation * (width // 2)))
        if not final:
            modules.append(nn.ReLU())
        channels = outputs
    return nn.Sequential(*modules)


def read_pairs(split):
    cache, splits = indices()
    with np.load(RUN / f"{split}.npz") as archive:
        data = dict(archive)
    if (str(data["manifest"]) != file_hash(cache / f"beat_{split}.jsonl")
            or str(data["features"]) != file_hash(Path(__file__).with_name("speech_features.py"))
            or data["recordings"].tolist() != [r["recording_id"] for r in splits[split]]
            or data["joints"].tolist() != JOINTS or int(data["fps"]) != FPS):
        raise ValueError(f"Stale {split} features. Run limb_training.speech_pairs again.")
    return data


def smooth(x):
    padded = F.pad(x, (2, 2), mode="replicate")
    return (padded[..., :-4] + 4 * padded[..., 1:-3] + 6 * padded[..., 2:-2]
            + 4 * padded[..., 3:-1] + padded[..., 4:]) / 16


def wrists(pose, offsets):
    # Apply the two shoulder chains in parallel, then the common spine.
    matrices = rotation_6d_to_matrix(pose.transpose(1, 2).reshape(len(pose), -1, len(JOINTS), 6))
    arms = matrices[:, :, 8:].reshape(len(pose), -1, 2, 4, 3, 3)
    bones = offsets[9:].reshape(2, 4, 3, 1)
    position = bones[:, 3]
    for i in (2, 1, 0):
        position = bones[:, i] + arms[:, :, :, i] @ position
    position = position.squeeze(-1).transpose(-1, -2)
    for i in (3, 2, 1, 0):
        position = offsets[i + 1, :, None] + matrices[:, :, i] @ position
    return position


def wrist_objective(predicted, actual, multiscale):
    def activity(position):
        change = position[:, 2:] - position[:, :-2]
        speed = change.norm(dim=2).mean(dim=2) * (FPS / 2)
        return F.avg_pool1d(speed[:, None], 11, 2).squeeze(1)

    generated, original = activity(predicted), activity(actual)
    a = generated - generated.mean(dim=1, keepdim=True)
    b = original - original.mean(dim=1, keepdim=True)
    correlation = (a * b).mean(1) / ((a.square().mean(1) + .0025) * (b.square().mean(1) + .0025)).sqrt()
    speed_loss = F.smooth_l1_loss(generated, original, beta=.12)
    loss = speed_loss - .15 * correlation.mean()
    if multiscale:
        # A fast wrist oscillation can achieve a plausible speed without making
        # a gesture. Constrain how far the hands travel over longer intervals.
        for lag in (6, 12, 24):
            predicted_travel = (predicted[:, lag:] - predicted[:, :-lag]).norm(dim=2)
            actual_travel = (actual[:, lag:] - actual[:, :-lag]).norm(dim=2)
            loss = loss + .4 * F.smooth_l1_loss(predicted_travel, actual_travel, beta=.08)
        loss = loss + 45 * predicted.diff(n=2, dim=1).square().mean()
    return loss


def loss_terms(prediction, target, norm, offsets, raw_target, multiscale):
    # Compare pose and changes over 200 ms. Also match motion activity per
    # arm in half-second neighborhoods to discourage static mean poses.
    pred = smooth(prediction)[:, :, MARGIN:-MARGIN]
    gold = target[:, :, MARGIN:-MARGIN]
    pose = F.smooth_l1_loss(pred, gold)
    delta = pred[:, :, 3:] - pred[:, :, :-3]
    gold_delta = gold[:, :, 3:] - gold[:, :, :-3]
    velocity = F.smooth_l1_loss(delta, gold_delta, beta=.25)
    acceleration = pred.diff(n=2, dim=2).square().mean()
    if raw_target is not None:
        mean, std = norm
        predicted = wrists(pred * std[:, None] + mean[:, None], offsets)
        energy = wrist_objective(predicted, raw_target[:, MARGIN:-MARGIN], multiscale)
        return pose, velocity, energy, acceleration

    def activity(change):
        arms = change[:, 48:].reshape(len(change), 2, 24, -1)
        return F.avg_pool1d(arms.abs().mean(2), 7, 3)
    energy = F.l1_loss(activity(delta), activity(gold_delta))
    return pose, velocity, energy, acceleration


def standardize(data, key, device):
    values = torch.from_numpy(data[key]).to(device)
    scale, mean = torch.std_mean(values, dim=0, correction=0)
    scale = scale.clamp_min(.04)
    return (values - mean) / scale, mean, scale


def window_starts(lengths):
    # Random crops must never join unrelated recordings.
    ends = np.cumsum(lengths)
    return np.concatenate([np.arange(stop - count, stop - WINDOW + 1) for stop, count in zip(ends, lengths)])


@torch.no_grad()
def validate(net, x, y, lengths, norm, offsets, use_wrists):
    # Score each full recording separately. Use the central frames to
    # compare predictions with the same recording shifted by half its length.
    net.eval()
    totals = []
    for audio, truth in zip(x.split(lengths), y.split(lengths)):
        prediction = smooth(net(audio.T[None]))[0].T
        predicted = prediction[MARGIN:-MARGIN, 48:]
        actual = truth[MARGIN:-MARGIN, 48:]
        speed = (predicted[3:] - predicted[:-3]).abs().mean(1)
        reference = (actual[3:] - actual[:-3]).abs().mean(1)
        if use_wrists:
            mean, std = norm
            poses = torch.stack([prediction, truth]) * std + mean
            positions = wrists(poses.transpose(1, 2), offsets)
            speed, reference = positions.diff(dim=1).norm(dim=2).mean(dim=2)
        speed, reference = F.avg_pool1d(torch.stack([speed, reference])[None], 9, 3)[0]
        speed = speed - speed.mean()
        reference = reference - reference.mean()
        corr = (speed * reference).sum() / (speed.norm() * reference.norm()).clamp_min(1e-6)
        aligned = (actual - predicted).abs().mean()
        shifted = (actual - predicted.roll(len(actual) // 2, 0)).abs().mean()
        if use_wrists:
            values = positions.diff(dim=1).norm(dim=2).mean(dim=(1, 2))
            ratio = values[0] / values[1].clamp_min(1e-6)
        else:
            ratio = predicted.diff(dim=0).abs().mean() / actual.diff(dim=0).abs().mean().clamp_min(1e-6)
        totals.append(torch.stack([aligned, shifted, actual.abs().mean(), corr, ratio]))
    stats = torch.stack(totals).cpu().numpy()
    errors = stats[:, :3].mean(axis=0)
    corr, ratio = np.median(stats[:, 3:], axis=0)
    # Timing is the primary objective, with penalties for motion collapse and
    # increased arm pose error. All checkpoint selection uses validation only.
    score = corr - .20 * abs(np.log(max(ratio, .01))) - (errors[0] / errors[2] - 1)
    return dict(zip(("aligned", "shifted", "mean_pose", "activity_corr", "speed_ratio", "score"),
                    map(float, [*errors, corr, ratio, score])))


def train(args, latent_factory=None, pair_loader=read_pairs):
    seed = getattr(args, "seed", SEED)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = True
    data = pair_loader("train")
    validation = pair_loader("validation")
    speech, xm, xs = standardize(data, "speech", device)
    motion, ym, ys = standardize(data, "motion", device)
    bones = _rig()[1].float().to(device)
    wrist_targets = None
    if args.wrists:
        with torch.no_grad():
            wrist_targets = torch.cat([wrists((chunk * ys + ym).T[None], bones)[0]
                                       for chunk in motion.split(8192)])
            # Fit the same output convention for each training speaker. Inference
            # takes audio only, with a single common mean pose.
            actors = np.repeat(data["speakers"], data["lengths"])
            for actor in np.unique(actors):
                rows = torch.as_tensor(np.flatnonzero(actors == actor), device=device)
                motion[rows] -= motion[rows].mean(0)
    val_speech = (torch.from_numpy(validation["speech"]).to(device) - xm) / xs
    val_motion = (torch.from_numpy(validation["motion"]).to(device) - ym) / ys
    # Optional global features have their own normalization fitted on training recordings.
    # Keep one vector per recording and gather only the sampled crops at training time.
    condition = None
    if "condition" in data:
        condition = torch.as_tensor(data["condition"], device=device)
        recording_ids = torch.as_tensor(np.repeat(np.arange(len(condition)), data["lengths"]), device=device)
        val_condition = np.repeat(validation["condition"], validation["lengths"], axis=0)
        val_speech = torch.cat((val_speech, torch.as_tensor(val_condition, device=device)), dim=1)
    starts = torch.from_numpy(window_starts(data["lengths"])).to(device)
    offsets = torch.arange(WINDOW, device=device)
    codes = None
    extra = {}
    if latent_factory is None:
        net = network().to(device)
    else:
        net, codes, extra = latent_factory(args, data, ym, ys, device)
    parameters = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=.0015, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00015)
    batches = int(np.ceil(len(speech) / (args.batch_size * (WINDOW - 2 * MARGIN))))
    settings = {"seed": seed, "layers": LAYERS, "joints": JOINTS, "fps": FPS,
                "train_manifest": str(data["manifest"]), "validation_manifest": str(validation["manifest"]),
                "features": str(data["features"]), "train_recordings": len(data["lengths"]),
                "train_hours": len(speech) / FPS / 3600, "train_speakers": sorted(set(data["speakers"].tolist())),
                "parameters": sum(p.numel() for p in parameters), "batch_size": args.batch_size,
                "epochs": args.epochs, "activity_weight": args.activity_weight, "wrists": args.wrists,
                "multiscale": args.multiscale, **extra}
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(settings), device, flush=True)
    history = []
    best = -float("inf")
    for epoch in range(1, args.epochs + 1):
        now = time.perf_counter()
        net.train()
        losses = torch.zeros(4 if codes is None else 5, device=device)
        for _ in range(batches):
            start = starts[torch.randint(len(starts), (args.batch_size,), device=device)]
            rows = start[:, None] + offsets
            x, y = speech[rows].transpose(1, 2), motion[rows].transpose(1, 2)
            if condition is not None:
                x = torch.cat((x, condition[recording_ids[start], :, None].expand(-1, -1, WINDOW)), dim=1)
            if codes is None:
                prediction = net(x)
            else:
                prediction, z = net(x, return_codes=True)
            target = None if wrist_targets is None else wrist_targets[rows]
            terms = loss_terms(prediction, y, (ym, ys), bones, target, args.multiscale)
            loss = terms[0] + .6 * terms[1] + args.activity_weight * terms[2] + 3 * terms[3]
            if codes is not None:
                latent = F.smooth_l1_loss(z[:, :, MARGIN:-MARGIN].transpose(1, 2),
                                          codes[rows[:, MARGIN:-MARGIN]])
                loss = loss + args.latent_weight * latent
                terms = (*terms, latent)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            losses += torch.stack(terms).detach()
        schedule.step()
        stats = validate(net, val_speech, val_motion, validation["lengths"].tolist(), (ym, ys), bones, args.wrists)
        stats.update(epoch=epoch, losses=(losses / batches).tolist(), seconds=time.perf_counter() - now)
        history.append(stats)
        print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in stats.items()}), flush=True)
        if stats["score"] > best:
            best = stats["score"]
            torch.save(dict(model=net.state_dict(), xm=xm, xs=xs, ym=ym, ys=ys,
                            settings=settings, validation=stats), out / "checkpoint.tmp")
            (out / "checkpoint.tmp").replace(out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--activity-weight", type=float, default=1.2)
    parser.add_argument("--wrists", action="store_true")
    parser.add_argument("--multiscale", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=RUN / "pilot")
    args = parser.parse_args()
    if args.multiscale:
        args.wrists = True
    train(args)
