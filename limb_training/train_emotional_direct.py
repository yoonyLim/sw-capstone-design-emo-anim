"""Matched Direct experiment with optional, recording-level emotion modulation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.emotion_inputs import DEFAULT_DIR, alignment
from limb_training.speech_features import FEATURES, FPS
from limb_training.speech_pairs import JOINTS
from limb_training.train_audio_condition import EMOTIONS
from limb_training.train_direct_speech import LAYERS, network, read_pairs, smooth, train

ROOT = PROJECT_ROOT / "runs/emotional_direct"
MODES = ("audio", "oracle", "embedding")
WIDTH = 64
ARCH = "direct_emotion_film_v1"


class EmotionDirect(nn.Module):
    """Direct with global channel-wise affine modulation after two temporal convolutions."""
    def __init__(self):
        super().__init__()
        self.backbone = network()
        self.mods = nn.ModuleList([nn.Linear(WIDTH, 128, bias=False) for _ in range(2)])
        for layer in self.mods:
            nn.init.zeros_(layer.weight)

    def forward(self, x):
        # Global condition is constant throughout each recording, even for random crops.
        audio, code = x[:, :FEATURES], x[:, FEATURES:, 0]
        for i, layer in enumerate(self.backbone):
            audio = layer(audio)
            if i in (0, 4):
                scale, shift = self.mods[i // 4](code).unsqueeze(2).chunk(2, dim=1)
                audio = (1 + scale) * audio + shift
        return audio


def vectors(mode, cache):
    n = len(cache["recordings"])
    cond = np.zeros((n, WIDTH), dtype=np.float32)
    if mode == "oracle":
        cond[:, :len(EMOTIONS)] = cache["oracle"]
    elif mode == "embedding":
        # Equalize typical condition norm with unit one-hot. No test-fitted scale.
        cond[:] = cache["embedding"] / np.sqrt(WIDTH)
    elif mode != "audio":
        raise ValueError(mode)
    if not np.isfinite(cond).all():
        raise ValueError("Nonfinite condition")
    return cond


def conditions(split, directory=DEFAULT_DIR):
    path = directory / f"{split}.npz"
    meta = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if meta["splits"][split]["sha256"] != file_hash(path) or meta["normalization_fit_split"] != "train":
        raise ValueError(f"Stale conditions: {split}")
    with np.load(path) as archive:
        cache = dict(archive)
    for key, val in alignment(split).items():
        if not np.array_equal(val, cache[key]):
            raise ValueError(f"Invalid {key} for {split}")
    if (cache["class_order"].tolist() != list(EMOTIONS) or str(cache["checkpoint"]) != meta["checkpoint_sha256"]
            or int(cache["fps"]) != FPS):
        raise ValueError("Mismatched condition encoder or annotation taxonomy")
    return cache


def matched(data, cache):
    """Slice frame arrays in original recording order using exclusive 15 Hz endpoints."""
    indices = cache["indices"]
    begin = np.cumsum(data["lengths"]) - data["lengths"]
    if (not np.array_equal(data["recordings"][indices], cache["recordings"])
            or not np.array_equal(data["speakers"][indices], cache["speakers"])
            or np.any(cache["starts"] < 0) or np.any(cache["stops"] > data["lengths"][indices])
            or np.any(cache["starts"] >= cache["stops"]) or np.any(np.diff(indices) <= 0)):
        raise ValueError("Invalid matched cohort")
    cuts = [slice(begin[i] + a, begin[i] + b) for i, a, b in zip(indices, cache["starts"], cache["stops"])]
    pair = dict(data, lengths=cache["stops"] - cache["starts"],
                recordings=cache["recordings"], speakers=cache["speakers"])
    for key in ("speech", "motion"):
        pair[key] = np.concatenate([data[key][cut] for cut in cuts])
    return pair


def train_one(args, mode):
    config = argparse.Namespace(**vars(args))
    config.run_dir = args.run_dir / mode
    if (config.run_dir / "best.pt").exists():
        raise FileExistsError(f"Choose a fresh run directory to keep {config.run_dir}")
    def pairs(split):
        cache = conditions(split, args.conditions)
        pair = matched(read_pairs(split), cache)
        pair["condition"] = vectors(mode, cache)
        return pair

    def factory(args, data, ym, ys, device):
        extra = {"architecture": ARCH, "condition": mode, "classes": list(EMOTIONS),
                 "condition_hashes": {k: file_hash(args.conditions / (k + ".npz")) for k in ("train", "validation")}}
        return EmotionDirect().to(device), None, extra

    print(f"Starting {mode}", flush=True)
    train(config, latent_factory=factory, pair_loader=pairs)


def load(path, directory=DEFAULT_DIR):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    settings = ck["settings"]
    if (settings["architecture"] != ARCH or settings["condition"] not in MODES
            or settings["joints"] != JOINTS or settings["layers"] != LAYERS or settings["fps"] != FPS
            or settings["classes"] != list(EMOTIONS)
            or settings["features"] != file_hash(Path(__file__).with_name("speech_features.py"))
            or any(file_hash(directory / f"{s}.npz") != h for s, h in settings["condition_hashes"].items())):
        raise ValueError("Incompatible emotion-conditioned checkpoint")
    net = EmotionDirect()
    net.load_state_dict(ck["model"])
    return net.eval(), ck


@torch.inference_mode()
def predict(net, ck, features, condition):
    c = torch.tensor(condition, dtype=torch.float32)
    if c.shape != (WIDTH,) or not c.isfinite().all():
        raise ValueError("Invalid condition")
    if ck["settings"]["condition"] == "audio" and c.any():
        raise ValueError("Audio control must receive a zero condition")
    x = (torch.as_tensor(features, dtype=torch.float32) - ck["xm"]) / ck["xs"]
    x = torch.cat((x, c.expand(len(x), -1)), dim=1)
    y = smooth(net(x.T[None]))[0].T
    return (y * ck["ys"] + ck["ym"]).numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--conditions", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--activity-weight", type=float, default=1.2)
    parser.set_defaults(wrists=True, multiscale=True)
    options = parser.parse_args()
    if min(options.epochs, options.batch_size) < 1:
        parser.error("Expected positive epochs and batch size")
    for arm in options.modes:
        train_one(options, arm)
