"""Evaluate a frozen audio-to-pose network and export it for Unity."""

import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from limb_training.config import PROJECT_ROOT, file_hash, read_config, resolve
from limb_training.dataset import load_stats
from limb_training.export_unity_prototype import runtime_quaternions
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.speech_features import FEATURES, speech_features
from limb_training.speech_metrics import evaluate
from limb_training.speech_pairs import JOINTS, RUN
from limb_training.train_audio_condition import as_float
from limb_training.train_direct_speech import network, read_pairs, smooth, LAYERS


ASSETS = PROJECT_ROOT / "unity/EmoAnimLab/Assets"
DEMO = ASSETS / "StreamingAssets/Speech demo.wav"


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if (settings["layers"] != LAYERS or settings["joints"] != JOINTS
            or settings["features"] != file_hash(Path(__file__).with_name("speech_features.py"))):
        raise ValueError("The audio features or network definition changed")
    net = network()
    net.load_state_dict(checkpoint["model"])
    return net.eval(), checkpoint


@torch.inference_mode()
def predict(net, checkpoint, features):
    x = (torch.from_numpy(features) - checkpoint["xm"]) / checkpoint["xs"]
    y = smooth(net(x.T[None]))[0].T
    return (y * checkpoint["ys"] + checkpoint["ym"]).reshape(-1, len(JOINTS), 6)


def report(path, split, net, checkpoint):
    data = read_pairs(split)
    cache = resolve(read_config(), "cache_root")
    for key in ("train", "validation"):
        if file_hash(cache / f"beat_{key}.jsonl") != checkpoint["settings"][key + "_manifest"]:
            raise ValueError("Training or selection split changed")
    lengths = data["lengths"]
    recordings = np.split(data["speech"], np.cumsum(lengths)[:-1])
    target = data["motion"].reshape(-1, len(JOINTS), 6)
    reference = checkpoint["ym"].numpy().reshape(len(JOINTS), 6)
    results = {}
    for name in ("aligned", "shifted_audio"):
        outputs = []
        for audio in recordings:
            if name == "shifted_audio":
                audio = np.roll(audio, len(audio) // 2, axis=0)
            outputs.append(predict(net, checkpoint, audio).numpy())
        results[name] = evaluate(np.concatenate(outputs), target, reference, lengths,
                                 data["speakers"], data["recordings"])
    scores = {"split": split, "manifest": str(data["manifest"]), "checkpoint": file_hash(path),
              "settings": checkpoint["settings"], "epoch": checkpoint["validation"]["epoch"],
              "method": "15 Hz smoothed network output before Unity silence and loop fades or style changes. "
                        "Shifted audio reruns the network after rolling each feature sequence by half its duration.",
              **results}
    (path.parent / f"{split}_metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False))
    for name, result in results.items():
        print(name, json.dumps(result["summary"]), flush=True)
    print("Speakers", json.dumps(results["aligned"]["by_speaker"]), flush=True)


def quaternion(values):
    matrices = rotation_6d_to_matrix(values).numpy()
    q = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat().reshape(*values.shape[:-1], 4)
    return runtime_quaternions(q)


def export(net, checkpoint):
    # The static rig is one training mean. No motion sequence or retrieval
    # library is required to evaluate this network.
    cache = resolve(read_config(), "cache_root")
    reference = torch.from_numpy(load_stats(cache)["rotations_6d_mean"]).float()
    layers = [m for m in net if isinstance(m, nn.Conv1d)]
    with TemporaryDirectory(dir=RUN) as folder:
        binary = Path(folder) / "direct_speech.bytes"
        with binary.open("wb") as handle:
            handle.write(struct.pack("<4siii", b"DSP1", len(layers), len(JOINTS), FEATURES))
            handle.write(np.asarray(JOINTS, dtype="<i4").tobytes())
            handle.write(quaternion(reference).tobytes())
            for name in ("xm", "xs", "ym", "ys"):
                handle.write(checkpoint[name].numpy().astype("<f4").tobytes())
            for layer in layers:
                handle.write(struct.pack("<iii", layer.out_channels, layer.kernel_size[0], layer.dilation[0]))
                for tensor in (layer.weight, layer.bias):
                    handle.write(tensor.detach().numpy().astype("<f4").tobytes())
        # Keep a sparse inference fixture outside Resources, for editor checks only.
        rate, samples = wavfile.read(DEMO)
        features = speech_features(as_float(samples), rate)
        rotations = quaternion(predict(net, checkpoint, features))
        frames = np.arange(12, len(features) - 12, 5)
        frames = [i for i in frames if all(features[t - 6:t + 7, 0].max() > .35
                                           for t in range(i - 4, i + 5))]
        fixture = Path(folder) / "direct_parity.bytes"
        with fixture.open("wb") as handle:
            handle.write(struct.pack("<4sii", b"DSPV", len(frames), len(JOINTS)))
            handle.write(np.asarray(JOINTS, dtype="<i4").tobytes())
            for i in frames:
                handle.write(struct.pack("<i", 4 * i + 2))
                handle.write(rotations[i].tobytes())
        fixture.replace(ASSETS / "Editor" / fixture.name)
        binary.replace(ASSETS / "Resources" / binary.name)
        print(f"Exported network and {len(frames)} parity frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--unity", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, weights = load(args.checkpoint)
    report(args.checkpoint, args.split, model, weights)
    if args.unity:
        export(model, weights)
