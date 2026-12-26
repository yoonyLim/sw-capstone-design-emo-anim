"""Pack the three matched seed-2026 Direct checkpoints and their WAV encoder for Unity.

All arrays use C order, little-endian float32. The parity file lives under
Assets/Editor and contains the demo's Python outputs before playback fades.
"""

from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
import torch
from torch import nn

from limb_training.config import file_hash, read_config, resolve
from limb_training.dataset import load_stats
from limb_training.emotion_inputs import CHECKPOINT, DEFAULT_DIR, encode_wav
from limb_training.export_direct_speech import ASSETS, DEMO, quaternion
from limb_training.speech_features import FEATURES, speech_features
from limb_training.speech_pairs import JOINTS
from limb_training.train_audio_condition import EMOTIONS, MEL_BANK, as_float, load_model
from limb_training.train_emotional_direct import MODES, ROOT, WIDTH, load, predict


def floats(value, shape, *, positive=False):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    a = np.asarray(value, dtype="<f4")
    if a.shape != shape or not np.isfinite(a).all() or (positive and (a <= 0).any()):
        raise ValueError(f"Invalid parameter, expected {shape}, got {a.shape}")
    return a.tobytes()


def pack_encoder():
    """EMC1 contains the two hidden layers. Emotion logits are never used."""
    encoder, state = load_model(CHECKPOINT)
    with np.load(DEFAULT_DIR / "train.npz") as stats:
        if (str(stats["checkpoint"]) != file_hash(CHECKPOINT)
                or state["normalization_fit_split"] != "train"
                or stats["class_order"].tolist() != list(EMOTIONS)):
            raise ValueError("Encoder and condition normalization do not match")
        return b"".join((
            struct.pack("<4si", b"EMC1", 179),
            floats(MEL_BANK.T, (32, 257)),
            floats(state["mean"], (179,)), floats(state["scale"], (179,), positive=True),
            floats(encoder[0].weight, (128, 179)), floats(encoder[0].bias, (128,)),
            floats(encoder[3].weight, (64, 128)), floats(encoder[3].bias, (64,)),
            floats(stats["mean"], (WIDTH,)), floats(stats["scale"], (WIDTH,), positive=True),
        ))


def pack_direct(net, checkpoint, rest):
    """DSP2 extends the DSP1 rig and Conv1d block with two [scale; shift] matrices."""
    layers = [m for m in net.backbone if isinstance(m, nn.Conv1d)]
    if len(layers) != 7 or len(net.mods) != 2 or any(mod.bias is not None for mod in net.mods):
        raise ValueError("Unexpected network architecture")
    out = BytesIO()
    out.write(struct.pack("<4siii", b"DSP2", len(layers), len(JOINTS), FEATURES))
    out.write(np.asarray(JOINTS, dtype="<i4").tobytes())
    out.write(floats(rest, (75, 4)))
    for name in ("xm", "xs", "ym", "ys"):
        size = FEATURES if name.startswith("x") else len(JOINTS) * 6
        out.write(floats(checkpoint[name], (size,), positive=name.endswith("s")))
    channels = FEATURES
    for layer in layers:
        size = layer.out_channels
        width = layer.kernel_size[0]
        out.write(struct.pack("<iii", size, width, layer.dilation[0]))
        out.write(floats(layer.weight, (size, channels, width)))
        out.write(floats(layer.bias, (size,)))
        channels = size
    for mod in net.mods:
        out.write(floats(mod.weight, (2 * WIDTH, WIDTH)))
    return out.getvalue()


def pack_parity(models, wav=DEMO):
    """EMP1 stores the normalized embedding and four smoothed 15 Hz xyzw tracks."""
    rate, samples = wavfile.read(wav)
    x = speech_features(as_float(samples), rate)
    code = encode_wav(wav) / np.float32(np.sqrt(WIDTH))
    out = BytesIO()
    out.write(struct.pack("<4si", b"EMP1", len(x)))
    out.write(floats(code, (WIDTH,)))
    unit = np.eye(WIDTH, dtype=np.float32)
    for mode, vector in (("audio", np.zeros_like(code)), ("embedding", code),
                         ("oracle", unit[EMOTIONS.index("happiness")]),
                         ("oracle", unit[EMOTIONS.index("sadness")])):
        poses = predict(*models[mode], x, vector)
        rotations = quaternion(torch.from_numpy(poses).reshape(len(x), len(JOINTS), 6))
        out.write(floats(rotations, (len(x), len(JOINTS), 4)))
    return out.getvalue()


@torch.inference_mode()
def export():
    cache = resolve(read_config(), "cache_root")
    rest = quaternion(torch.from_numpy(load_stats(cache)["rotations_6d_mean"]).float())
    comparison = json.loads((ROOT / "test/comparison.json").read_text(encoding="utf-8"))
    models, files = {}, {}
    for mode in MODES:
        source = ROOT / mode / "best.pt"
        net, ck = load(source)
        settings = ck["settings"]
        reported = comparison["models"][mode]
        if (settings["condition"] != mode or settings["seed"] != 2026
                or ck["validation"]["epoch"] != reported["epoch"]
                or file_hash(source) != reported["checkpoint"]):
            raise ValueError(f"Unexpected {mode} checkpoint")
        models[mode] = (net, ck)
        files[f"Resources/paired_{mode}.bytes"] = pack_direct(net, ck, rest)
    files["Resources/emotion_encoder.bytes"] = pack_encoder()
    files["Editor/emotion_parity.bytes"] = pack_parity(models)
    # Stage outside Assets to avoid importing partially written files in the Editor.
    with TemporaryDirectory(dir=ROOT) as directory:
        for name, data in files.items():
            (Path(directory) / Path(name).name).write_bytes(data)
        for name, data in files.items():
            dst = ASSETS / name
            if not dst.exists() or dst.read_bytes() != data:
                (Path(directory) / dst.name).replace(dst)
            print(name, len(data), file_hash(dst))


if __name__ == "__main__":
    torch.set_num_threads(4)
    export()
