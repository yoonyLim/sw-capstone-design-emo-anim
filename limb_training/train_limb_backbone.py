"""Fit an audio-only six-code predictor on the Direct emotion experiment's exact clips."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.speech_latents import AUTOENCODER, CACHE, PARTS, RUN, WIDTH, read_codes, settings
from limb_training.speech_pairs import RUN as PAIRS
from limb_training.train_direct_speech import train
from limb_training.train_emotional_direct import DEFAULT_DIR
from limb_training.train_latent_speech import load, prepare
from limb_training.train_separated_activity import cohort


OUT = PROJECT_ROOT / "runs/limb_specific"


def crop_teacher(data, path):
    """Check the original teacher in archive order before applying matched train cuts."""
    with np.load(PAIRS / "train.npz") as original:
        lengths = original["lengths"]
        names = original["recordings"]
        manifest = str(original["manifest"])
    with np.load(DEFAULT_DIR / "train.npz") as cuts:
        indices, starts, stops = [cuts[k] for k in ("indices", "starts", "stops")]
    if (manifest != str(data["manifest"]) or not np.array_equal(names[indices], data["recordings"])
            or not np.array_equal(stops - starts, data["lengths"]) or np.any(starts < 0)
            or np.any(stops > lengths[indices]) or np.any(np.diff(indices) <= 0)):
        raise ValueError("Training teacher and speech crops disagree")
    raw = read_codes(AUTOENCODER, CACHE, dict(lengths=lengths, manifest=manifest))
    if raw.shape != (int(lengths.sum()), len(PARTS) * WIDTH) or raw.dtype != np.float32:
        raise ValueError("Expected six 32-D code groups in the original training archive")
    offset = (np.cumsum(lengths) - lengths)[indices]
    values = np.concatenate([raw[i+a:i+b] for i, a, b in zip(offset, starts, stops)])
    if values.shape[0] != len(data["speech"]) or not np.isfinite(values).all():
        raise ValueError("Invalid cropped teacher")
    # Preserve prepare()'s length and encoder checks. No validation codes are used.
    np.savez(path, codes=values, lengths=data["lengths"], settings=json.dumps(settings(AUTOENCODER, manifest)))


def run(output, seeds):
    torch.set_num_threads(4)
    dirs = [output / str(seed) / "latent" for seed in seeds]
    if len(set(dirs)) != len(dirs) or any(d.exists() for d in dirs):
        raise FileExistsError("Choose fresh latent training folders for each seed")
    data, val = cohort()
    pairs = {"train": data, "validation": val}
    previous = torch.load(RUN / "multiscale/best.pt", map_location="cpu", weights_only=True)
    legacy = previous["settings"]
    if (legacy["teacher_cache"] != file_hash(CACHE) or legacy["autoencoder"] != file_hash(AUTOENCODER)
            or any(legacy[k + "_manifest"] != str(d["manifest"]) for k, d in pairs.items())):
        raise ValueError("Changed training sources since the multiscale experiment")
    hashes = {s: file_hash(DEFAULT_DIR / f"{s}.npz") for s in pairs}
    options = {k: legacy[k] for k in ("epochs", "batch_size", "wrists", "multiscale",
                                      "activity_weight", "latent_weight")}
    # The original multiscale fit predated optional speaker centering of codes.
    options["center_codes"] = legacy.get("center_codes", False)

    def factory(args, training, ym, ys, device):
        if training is not data:
            raise ValueError("Only training recordings can provide teacher targets")
        net, codes, cfg = prepare(args, training, ym, ys, device)
        if any(p.requires_grad for p in net.decoders.parameters()):
            raise ValueError("Motion decoders must be frozen")
        cfg.update(condition_hashes=hashes, source_teacher_cache=legacy["teacher_cache"],
                   validation_recordings=len(val["lengths"]), teacher_frames=int(codes.shape[0]),
                   validation_speakers=sorted(set(val["speakers"].tolist())))
        return net, codes, cfg

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix="teacher_") as temp:
        cache = Path(temp) / "matched_train_codes.npz"
        crop_teacher(data, cache)
        for seed, directory in zip(seeds, dirs):
            directory.mkdir(parents=True)
            args = argparse.Namespace(seed=seed, run_dir=directory, cache=cache,
                                      autoencoder=AUTOENCODER, **options)
            print(f"Starting seed {seed} in {directory}", flush=True)
            with (directory / "training.log").open("x", encoding="utf-8") as log, redirect_stdout(log):
                train(args, latent_factory=factory, pair_loader=pairs.__getitem__)
            net, ck = load(directory / "best.pt")
            history = json.loads((directory / "history.json").read_text())
            if (len(history) != options["epochs"] or ck["validation"] != max(history, key=lambda r: r["score"])
                    or any(not torch.equal(v, previous["model"]["decoders." + k])
                           for k, v in net.decoders.state_dict().items())):
                raise ValueError("Invalid selected epoch or modified decoder")
            print(seed, ck["validation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027])
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.output, args.seeds)
