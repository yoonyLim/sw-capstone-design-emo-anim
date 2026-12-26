"""On validation only, compare speech prediction with decoding real motion codes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from limb_training.conditioned import load_baseline
from limb_training.config import file_hash
from limb_training.speech_latents import AUTOENCODER, encode_recording
from limb_training.speech_metrics import evaluate
from limb_training.speech_pairs import JOINTS, indices
from limb_training.train_direct_speech import read_pairs, smooth
from limb_training.train_latent_speech import load


@torch.inference_mode()
def diagnose(path, autoencoder):
    net, ckpt = load(path)
    baseline, original = load_baseline(autoencoder, "cpu")
    if original["train_index_sha256"] != ckpt["settings"]["train_manifest"]:
        raise ValueError("Autoencoder train split mismatch")
    if file_hash(autoencoder) != ckpt["settings"]["autoencoder"]:
        raise ValueError("Autoencoder checkpoint mismatch")
    for key, value in baseline.decoders.state_dict().items():
        if not torch.equal(net.decoders.state_dict()[key], value):
            raise ValueError(f"Decoder weight changed during training in {key}")
    validation = read_pairs("validation")
    if str(validation["manifest"]) != ckpt["settings"]["validation_manifest"]:
        raise ValueError("Validation split mismatch")
    outputs = []
    rows = indices()[1]["validation"]
    for row, count in zip(rows, validation["lengths"]):
        directory = Path(row["cache_directory"])
        meta = json.loads((directory / "metadata.json").read_text())
        if meta["recipe_id"] != row["recipe_id"] or meta["frames"] != row["cache_frames"]:
            raise ValueError("Motion source mismatch")
        motion, velocity = [torch.from_numpy(np.load(directory / (name + ".npy")))
                            for name in ("rotations_6d", "root_velocity")]
        codes = encode_recording(baseline, motion, velocity, int(count))
        normalized = ((codes - net.zm) / net.zs).T[None]
        pred = smooth(net.decode(normalized))[0].T
        outputs.append((pred * net.ys + net.ym).reshape(-1, len(JOINTS), 6).numpy())
    scores = evaluate(np.concatenate(outputs), validation["motion"].reshape(-1, len(JOINTS), 6),
                      net.ym.numpy().reshape(len(JOINTS), 6), validation["lengths"],
                      validation["speakers"], validation["recordings"])
    result = dict(split="validation", checkpoint=file_hash(path), autoencoder=file_hash(autoencoder),
                  frozen_decoder_weights_exact=True, manifest=str(validation["manifest"]),
                  method="Diagnostic using the actual motion and root velocity. The speech network is bypassed. "
                         "This measures reconstruction with the same decoding and smoothing used at inference.",
                  reconstruction=scores)
    (path.parent / "validation_reconstruction.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(scores["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--autoencoder", type=Path, default=AUTOENCODER)
    args = parser.parse_args()
    torch.set_num_threads(4)
    diagnose(args.checkpoint, args.autoencoder)
