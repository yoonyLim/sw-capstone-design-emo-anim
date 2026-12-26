"""Fit a speech embedding to within-speaker gesture size and validate pause control."""
import argparse
import itertools
import json
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from limb_training.config import file_hash
from limb_training.separated import VERSION, branches, hold, intensity, scale_motion, sources, source_models
from limb_training.speech_metrics import ACTIVE_SPEED, FPS, SMOOTH_SECONDS, _rig
from limb_training.train_direct_speech import wrists
from limb_training.train_emotional_direct import conditions, vectors
from limb_training.train_separated_activity import OUT, cohort

PENALTIES = (1., 10., 100., 1000.)
GRID = list(itertools.product((-.8, -.5, -.25, 0., .25), (.45, .7, 1.), (1., 1.3, 1.6)))


@torch.inference_mode()
def positions(poses, device):
    bones = _rig()[1].float().to(device)
    blocks = []
    for begin in range(0, len(poses), 32768):
        x = torch.from_numpy(poses[begin:begin+32768].reshape(1, -1, 96)).to(device)
        blocks.append(wrists(x.transpose(1, 2), bones)[0].cpu().numpy())
    return np.concatenate(blocks).astype(np.float64)


def traces(xyz, lengths):
    rows = np.split(xyz, np.cumsum(lengths)[:-1])
    speeds = [np.linalg.norm(np.diff(x, axis=0), axis=1).mean(1) * FPS for x in rows]
    spread = [np.sqrt(x.var(0).sum(0)).mean() for x in rows]
    return speeds, np.array(spread)


def log_size(speeds, spread):
    # The target describes gesture magnitude, not the times at which gestures occur.
    return .5 * (np.log(np.array([s.mean() for s in speeds]) + .02) + np.log(spread + .01))


def center_by_speaker(x, speakers):
    out = np.asarray(x, dtype=np.float64).copy()
    for s in np.unique(speakers):
        ids = speakers == s
        out[ids] -= out[ids].mean(0)
    return out


def fit_style(training, validation):
    # Each speaker contributes equal total weight. No test or validation centering
    # is required in deployment. The intercept is absorbed by the validation gain.
    def examples(record):
        cache, (speeds, spread) = record
        ids = cache["speakers"]
        x = center_by_speaker(vectors("embedding", cache), ids)
        y = center_by_speaker(log_size(speeds, spread), ids)
        _, index, counts = np.unique(ids, return_inverse=True, return_counts=True)
        sample = 1 / counts[index]
        return x, y, sample / sample.mean()
    x, y, sample = examples(training)
    vx, vy, vw = examples(validation)
    variants = []
    for penalty in PENALTIES:
        w = np.linalg.solve((x.T * sample) @ x + penalty*np.eye(x.shape[1]), (x.T * sample) @ y)
        err = np.average((np.clip(vx @ w, -.35, .35) - vy)**2, weights=vw)
        variants.append((float(err), penalty, w.astype(np.float32)))
    error, penalty, weights = min(variants, key=lambda item: item[0])
    return weights, dict(penalty=penalty, validation_mse=error, zero_mse=float(np.average(vy**2, weights=vw)),
                         grid=[dict(penalty=p, mse=e) for e, p, _ in variants])


def score(tracks, truth):
    pred, spread = tracks
    target, reference = truth
    rate, real = np.concatenate(pred), np.concatenate(target)
    stopped, paused = rate <= ACTIVE_SPEED, real <= ACTIVE_SPEED
    f1 = 2*(stopped & paused).sum()/max(1, stopped.sum()+paused.sum())
    delay = []
    for a,b in zip(pred, target):
        smooth = gaussian_filter1d(np.stack([a, b]), SMOOTH_SECONDS*FPS, axis=1)
        smooth -= smooth.mean(1, keepdims=True)
        delay.append(smooth[0] @ smooth[1] / max(1e-12, np.linalg.norm(smooth[0]) * np.linalg.norm(smooth[1])))
    timing = np.median(delay)
    speed_err = np.mean([abs(a.mean()-b.mean()) for a,b in zip(pred,target)])
    spread_err = np.mean(abs(spread-reference))
    active_err = np.mean([abs((a>ACTIVE_SPEED).mean()-(b>ACTIVE_SPEED).mean()) for a,b in zip(pred,target)])
    objective = timing + .5*f1 - speed_err - .75*spread_err - .35*active_err
    return dict(timing=float(timing), pause_f1=float(f1), active=float(1-stopped.mean()),
                activity_mae=float(active_err), speed_mae=float(speed_err), spread_mae_m=float(spread_err),
                score=float(objective))


def fit(seed, val, cache, truth, weights, style_report, device):
    out = OUT / str(seed)
    if (out / "separated.pt").exists():
        raise FileExistsError("A frozen result already exists")
    models = source_models(seed)
    if set(val["speakers"]) & set(models[1]["settings"]["train_speakers"]):
        raise ValueError("Training speaker in validation")
    sections = np.split(val["speech"], np.cumsum(val["lengths"])[:-1])
    inputs = [branches(models, x) for x in sections]
    factors = [intensity(weights, code) for code in vectors("embedding", cache)]
    def evaluate(tracks):
        return score(traces(positions(np.concatenate(tracks), device), val["lengths"]), truth)
    audio_only = evaluate([x for x,_ in inputs])
    rows = []
    for (threshold, alpha), group in itertools.groupby(GRID, key=lambda p: p[:2]):
        poses = [hold(x, raw, threshold, alpha) for x,raw in inputs]
        for _, _, gain in group:
            metrics = evaluate([scale_motion(p, gain*f) for p,f in zip(poses, factors)])
            rows.append(dict(threshold=threshold, alpha=alpha, gain=gain, **metrics))
    selected = max(rows, key=lambda r: r["score"])
    report = dict(seed=seed, audio_only=audio_only, style=style_report,
                  selection="validation median timing + 0.5 pooled pause F1 - mean absolute speed error (m/s) "
                            "- 0.75 mean absolute spread error (m) - 0.35 active fraction MAE",
                  selected=selected, grid=rows, validation_recordings=len(sections))
    (out/"validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    checkpoint = dict(version=VERSION, seed=seed, weights=torch.from_numpy(weights),
                      sources=[file_hash(p) for p in sources(seed)], penalty=style_report["penalty"],
                      **{k:selected[k] for k in ("threshold","alpha","gain")})
    torch.save(checkpoint, out/"separated.pt")
    print(seed, "audio", audio_only, "selected", selected, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027])
    args = parser.parse_args()
    now = time.perf_counter()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = cohort()
    pairs = []
    for name, data in (("train", train), ("validation", val)):
        cache = conditions(name)
        if not np.array_equal(cache["recordings"], data["recordings"]):
            raise ValueError("Unexpected style training order")
        pairs.append((cache, traces(positions(data["motion"], device), data["lengths"])))
    del train
    weights, style = fit_style(*pairs)
    print(style, flush=True)
    for seed in args.seeds:
        fit(seed, val, *pairs[1], weights, style, device)
    print("Fitting and validation seconds", time.perf_counter()-now)


if __name__ == "__main__":
    main()
