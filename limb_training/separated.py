"""Offline gesture synthesis with separate speech timing, activity and amplitude paths."""
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import expit
import torch

from limb_training.config import file_hash
from limb_training.train_emotional_direct import ROOT, WIDTH, load, predict
from limb_training.train_separated_activity import OUT, load as load_activity

VERSION = "direct_separated_v1"
ZERO = np.zeros(WIDTH, dtype=np.float32)


def timing_folder(seed):
    if seed not in (2026, 2027):
        raise ValueError("Unknown timing run")
    return ROOT if seed == 2026 else ROOT / "seed2027"


def sources(seed):
    return (timing_folder(seed) / "audio/best.pt", OUT / str(seed) / "activity/best.pt")


def source_models(seed):
    direct_path, activity_path = sources(seed)
    timing, ck = load(direct_path)
    head, ac = load_activity(activity_path)
    t, a = ck["settings"], ac["settings"]
    if (t["condition"] != "audio" or t["seed"] != seed or a["seed"] != seed
            or any(t[k] != a[k] for k in ("train_manifest", "validation_manifest", "condition_hashes", "features", "joints"))
            or not all(torch.allclose(ck[k], ac[k]) for k in ("xm", "xs"))):
        raise ValueError("Timing and activity checkpoints do not match")
    return timing, ck, head, ac


@torch.inference_mode()
def branches(models, features):
    timing, ck, head, ac = models
    if not len(features) or not np.isfinite(features).all():
        raise ValueError("Invalid speech features")
    base = predict(timing, ck, features, ZERO)
    x = (torch.as_tensor(features, dtype=torch.float32) - ac["xm"]) / ac["xs"]
    raw = head(x.T[None])[0, 0].numpy()
    smoothed = convolve1d(raw, np.array([1,4,6,4,1])/16., mode="nearest")
    return base, smoothed


def _bidirectional(pose, update):
    # The score at t describes the interval ending at t, in both directions.
    output = np.empty_like(pose)
    output[0] = pose[0]
    for t in range(1, len(pose)):
        output[t] = output[t-1] + update[t] * (pose[t] - output[t-1])
    reverse = pose[-1].copy()
    output[-1] += reverse
    for t in range(len(pose)-2, -1, -1):
        reverse += update[t+1] * (pose[t] - reverse)
        output[t] += reverse
    return output * np.float32(.5)


# Optional acceleration. The identical NumPy recurrence works without Numba.
try:
    from numba import njit
    _bidirectional = njit(cache=True)(_bidirectional)
except ImportError:
    pass


def hold(base, logits, threshold, alpha):
    if (base.shape != (len(logits), 96) or not len(logits) or logits.ndim != 1
            or not np.isfinite(logits).all() or not np.isfinite(threshold) or not 0 < alpha <= 1):
        raise ValueError("Invalid activity track or parameters")
    gate = expit(6 * (logits - threshold))
    return _bidirectional(np.ascontiguousarray(base, dtype=np.float32),
                          (alpha * (.01 + .99 * gate)).astype(np.float32))


def intensity(weights, vector):
    if vector.shape != (WIDTH,) or weights.shape != vector.shape or not np.isfinite(vector).all():
        raise ValueError("Expected one finite emotion code")
    return float(np.exp(np.clip(weights @ vector, -.35, .35)))


def scale_motion(poses, gain):
    if not np.isfinite(gain) or gain <= 0 or not np.isfinite(poses).all():
        raise ValueError("Invalid motion gain or pose")
    center = poses.mean(0, dtype=np.float64).astype(np.float32)
    return (center + np.float32(gain) * (poses - center)).reshape(-1, 16, 6)


def amplify(poses, code, config):
    return scale_motion(poses, config["gain"] * intensity(config["weights"], code))


def synthesize(base, logits, vector, config):
    filtered = hold(base, logits, config["threshold"], config["alpha"])
    return amplify(filtered, vector, config)


def load_separated(seed=2026):
    ck = torch.load(OUT / str(seed) / "separated.pt", map_location="cpu", weights_only=True)
    if (ck["version"] != VERSION or ck["seed"] != seed
            or ck["sources"] != [file_hash(p) for p in sources(seed)]
            or not torch.isfinite(ck["weights"]).all()):
        raise ValueError("Changed separated model or frozen source weights")
    ck["weights"] = ck["weights"].numpy()
    return source_models(seed), ck


def generate(wav, seed=2026):
    from scipy.io import wavfile
    from limb_training.emotion_inputs import encode_wav
    from limb_training.speech_features import speech_features
    from limb_training.train_audio_condition import as_float
    models, config = load_separated(seed)
    rate, samples = wavfile.read(wav)
    x = speech_features(as_float(samples), rate)
    vector = encode_wav(wav) / np.float32(np.sqrt(WIDTH))
    return synthesize(*branches(models, x), vector, config)


if __name__ == "__main__":
    import argparse
    from limb_training.generate_emotional_direct import save_bvh
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2026, choices=(2026, 2027))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".bvh" or args.output.exists():
        parser.error("Provide a new .bvh output file")
    torch.set_num_threads(4)
    save_bvh(generate(args.wav, args.seed), args.output)
    print("Verified", args.output)
