"""Predict the five-part Autoencoder's codes from speech, with frozen motion decoders."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from limb_training.conditioned import load_baseline
from limb_training.config import file_hash
from limb_training.export_direct_speech import report
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.models import PartDecoder
from limb_training.speech_latents import AUTOENCODER, CACHE, PARTS, RUN, WIDTH, read_codes
from limb_training.speech_pairs import FPS, JOINTS
from limb_training.train_direct_speech import LAYERS, network, train


class LatentSpeech(nn.Module):
    """Only the temporal feature extractor and code head receive updates."""

    def __init__(self, parts, zm, zs, ym, ys):
        super().__init__()
        self.audio = network(len(PARTS) * WIDTH)
        self.decoders = nn.ModuleDict()
        order = []
        for name in PARTS[1:]:
            outputs = parts[name]["output_indices"]
            self.decoders[name] = PartDecoder(WIDTH, len(outputs))
            order.extend(outputs)
        if sorted(order) != list(range(len(order))):
            raise ValueError("Each decoded joint must occur exactly once")
        self.decoders.requires_grad_(False)
        self.register_buffer("order", torch.argsort(torch.tensor(order)))
        self.register_buffer("joints", torch.tensor(JOINTS))
        for key, value in (("zm", zm), ("zs", zs), ("ym", ym), ("ys", ys)):
            self.register_buffer(key, value.detach().clone())

    def decode(self, z, full_body=False):
        """Decode at the 15 Hz code rate. The 60 Hz interpolation adds no new code."""
        codes = dict(zip(PARTS, (z * self.zs[:, None] + self.zm[:, None]).split(WIDTH, dim=1)))
        decoded = []
        for name, decoder in self.decoders.items():
            values = decoder(codes[name], codes["shared"], z.shape[-1])
            decoded.append(values.transpose(1, 2).unflatten(2, (-1, 6)))
        raw = torch.cat(decoded, dim=2)
        if full_body:
            return raw.index_select(2, self.order)
        # The direct model targets the first two rows of proper rotation matrices.
        raw = raw.index_select(2, self.order[self.joints])
        pose = rotation_6d_to_matrix(raw)[..., :2, :].flatten(2)
        return ((pose - self.ym) / self.ys).transpose(1, 2)

    def forward(self, audio, return_codes=False):
        z = self.audio(audio)
        prediction = self.decode(z)
        return (prediction, z) if return_codes else prediction


def prepare(args, data, ym, ys, device):
    ae, original = load_baseline(args.autoencoder, "cpu")
    if original["train_index_sha256"] != str(data["manifest"]):
        raise ValueError("Autoencoder and speech model must share the training split")
    values = torch.from_numpy(read_codes(args.autoencoder, args.cache, data)).to(device)
    zs, zm = torch.std_mean(values, dim=0, correction=0)
    zs.clamp_min_(1e-4)
    values.sub_(zm).div_(zs)
    if args.center_codes:
        # Mirror the direct model's speaker-centering of motion targets. Keep
        # one global decode mean and never require speaker IDs at inference.
        actors = np.repeat(data["speakers"], data["lengths"])
        for actor in np.unique(actors):
            rows = torch.as_tensor(np.flatnonzero(actors == actor), device=device)
            values[rows] -= values[rows].mean(0)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite standardized codes")
    net = LatentSpeech(ae.parts, zm, zs, ym, ys)
    net.decoders.load_state_dict(ae.decoders.state_dict())
    net.to(device)
    settings = dict(architecture="five_part_latent_v1", parts=ae.parts, code_order=PARTS, width=WIDTH,
                    latent_weight=args.latent_weight, center_codes=args.center_codes,
                    autoencoder=file_hash(args.autoencoder),
                    autoencoder_epoch=original["epoch"] + 1, frozen_parameters=sum(
                        p.numel() for p in net.decoders.parameters()), teacher_cache=file_hash(args.cache))
    return net, values, settings


def load(path):
    """Restore audio-only inference without requiring a training cache or teacher."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if (settings.get("architecture") != "five_part_latent_v1" or settings["layers"] != LAYERS
            or settings["joints"] != JOINTS or settings["fps"] != FPS or settings["code_order"] != PARTS
            or settings["width"] != WIDTH
            or settings["features"] != file_hash(Path(__file__).with_name("speech_features.py"))):
        raise ValueError("The feature, skeleton or network definition changed")
    state = checkpoint["model"]
    net = LatentSpeech(settings["parts"], state["zm"], state["zs"], checkpoint["ym"], checkpoint["ys"])
    net.load_state_dict(state)
    if not all(torch.isfinite(value).all() for value in net.state_dict().values()):
        raise ValueError("Nonfinite parameters")
    return net.eval(), checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autoencoder", type=Path, default=AUTOENCODER)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--activity-weight", type=float, default=1.2)
    parser.add_argument("--latent-weight", type=float, default=.25)
    parser.add_argument("--center-codes", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=RUN / "multiscale")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.set_defaults(wrists=True, multiscale=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.evaluate:
        report(args.evaluate, args.split, *load(args.evaluate))
    else:
        if args.split != "validation":
            parser.error("Use --evaluate to score a frozen checkpoint on test")
        if args.batch_size < 1 or args.epochs < 1 or args.latent_weight <= 0:
            parser.error("Batch size, epochs and latent weight must be positive")
        if (args.run_dir / "best.pt").exists():
            parser.error("Please use a new run directory to preserve the existing model")
        train(args, latent_factory=prepare)
        path = args.run_dir / "best.pt"
        report(path, "validation", *load(path))
