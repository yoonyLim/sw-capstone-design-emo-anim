"""Build training targets with the original frozen 60 Hz five-part Autoencoder."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from limb_training.conditioned import load_baseline
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.speech_pairs import FPS, RUN as PAIRS, indices


RUN = PROJECT_ROOT / "runs/latent_speech"
AUTOENCODER = PROJECT_ROOT / "runs/limb_reconstruction/last.pt"
CACHE = RUN / "train_codes.npz"
PARTS = ("shared", "torso", "right_arm", "left_arm", "right_leg", "left_leg")
WIDTH = 32
WINDOW = 64
STRIDE = 32
DOWNSAMPLE = 4


@torch.no_grad()
def encode_recording(model, rotations, velocity, count):
    """Use central codes of overlapping windows so the encoder sees its training context."""
    if not (rotations.shape == (len(velocity), model.joints, 6) and velocity.shape[1:] == (3,)
            and count > 0 and abs(len(velocity) - DOWNSAMPLE * count) <= DOWNSAMPLE):
        raise ValueError("Mismatched recording and speech lengths")
    frames = DOWNSAMPLE * count
    margin = (WINDOW - STRIDE) // 2
    # Each crop is taken from only this recording, including both ragged ends.
    starts = torch.arange(0, frames, STRIDE, device=rotations.device)
    index = starts[:, None] + torch.arange(WINDOW, device=rotations.device) - margin
    index = index.clamp(0, min(frames, len(velocity)) - 1)
    blocks = []
    for rows in index.split(256):
        codes = model.encode(rotations[rows], velocity[rows])
        joint = torch.cat([codes[k] for k in PARTS], dim=1)
        crop = margin // DOWNSAMPLE
        blocks.append(joint[:, :, crop:-crop].transpose(1, 2).flatten(0, 1))
    return torch.cat(blocks)[:count]


def settings(autoencoder, manifest):
    return dict(autoencoder=file_hash(autoencoder), manifest=manifest, parts=list(PARTS), width=WIDTH,
                window=WINDOW, stride=STRIDE, fps=FPS, encoder=file_hash(Path(__file__).with_name("models.py")),
                recipe=file_hash(__file__))


def prepare(autoencoder, path):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_baseline(autoencoder, device)
    root, splits = indices()
    rows = splits["train"]
    cfg = checkpoint["config"]
    meta = settings(autoencoder, file_hash(root / "beat_train.jsonl"))
    if (meta["manifest"] != checkpoint["train_index_sha256"]
            or cfg["motion"]["target_fps"] != FPS * DOWNSAMPLE
            or cfg["training"]["limb_channels"] != WIDTH or cfg["motion"]["window_frames"] != WINDOW):
        raise ValueError("Incompatible Autoencoder, speech pair cache or training split")
    with np.load(PAIRS / "train.npz") as data:
        lengths = data["lengths"]
        if (str(data["manifest"]) != meta["manifest"] or int(data["fps"]) != FPS
                or data["recordings"].tolist() != [r["recording_id"] for r in rows]):
            raise ValueError("Rebuild the train split with limb_training.speech_pairs")
    print("Training codes", meta, device, flush=True)
    path.parent.mkdir(exist_ok=True, parents=True)
    values = np.empty((int(lengths.sum()), len(PARTS) * WIDTH), dtype=np.float32)
    pos = 0
    for i, (row, n) in enumerate(zip(rows, lengths), 1):
        directory = Path(row["cache_directory"])
        info = json.loads((directory / "metadata.json").read_text())
        if (info["recipe_id"] != row["recipe_id"] or info["frames"] != row["cache_frames"]
                or info["fps"] != FPS * DOWNSAMPLE):
            raise ValueError(f"Invalid motion source for {row['recording_id']}")
        motion, velocity = [torch.from_numpy(np.load(directory / (name + ".npy"))).to(device)
                            for name in ("rotations_6d", "root_velocity")]
        codes = encode_recording(model, motion, velocity, int(n))
        values[pos:pos + n] = codes.cpu().numpy()
        pos += n
        if i % 100 == 0:
            print(f"{i}/{len(rows)} recordings", flush=True)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite training codes")
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, codes=values, lengths=lengths, settings=json.dumps(meta))
    temp.replace(path)
    print(f"Saved {values.shape} training codes to {path}", flush=True)


def read_codes(autoencoder, path, data):
    with np.load(path) as archive:
        if (json.loads(str(archive["settings"])) != settings(autoencoder, str(data["manifest"]))
                or not np.array_equal(data["lengths"], archive["lengths"])):
            raise ValueError("Stale motion codes. Run limb_training.speech_latents first.")
        return archive["codes"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autoencoder", type=Path, default=AUTOENCODER)
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    prepare(args.autoencoder, args.cache)
