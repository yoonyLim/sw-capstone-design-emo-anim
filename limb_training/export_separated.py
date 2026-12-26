"""Pack the activity and intensity modules for the seed-2026 Unity comparison."""
from io import BytesIO
import struct
from tempfile import TemporaryDirectory

import torch
from torch import nn

from limb_training.config import file_hash, read_config, resolve
from limb_training.dataset import load_stats
from limb_training.export_direct_speech import ASSETS, DEMO, quaternion
from limb_training.export_emotion_unity import floats, pack_direct, pack_encoder
from limb_training.separated import load_separated, generate
from limb_training.train_separated_activity import OUT


def pack_activity(net, ck, config):
    layers = [layer for layer in net if isinstance(layer, nn.Conv1d)]
    if len(layers) != 7 or layers[-1].out_channels != 2:
        raise ValueError("Unexpected activity network")
    out = BytesIO()
    out.write(struct.pack("<4si", b"SEP1", len(layers)))
    out.write(floats(ck["xm"], (12,)))
    out.write(floats(ck["xs"], (12,), positive=True))
    for layer in layers:
        size, width = layer.out_channels, layer.kernel_size[0]
        out.write(struct.pack("<iii", size, width, layer.dilation[0]))
        out.write(floats(layer.weight, (size,layer.in_channels,width)))
        out.write(floats(layer.bias, (size,)))
    out.write(floats(config["weights"], (64,)))
    out.write(struct.pack("<3f", config["threshold"], config["alpha"], config["gain"]))
    return out.getvalue()


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    (net, ck, head, ac), config = load_separated()
    rest = quaternion(torch.from_numpy(load_stats(resolve(read_config(), "cache_root"))["rotations_6d_mean"]).float())
    if ((ASSETS/"Resources/paired_audio.bytes").read_bytes() != pack_direct(net, ck, rest)
            or (ASSETS/"Resources/emotion_encoder.bytes").read_bytes() != pack_encoder()):
        raise ValueError("Re-export seed 2026 using limb_training.export_emotion_unity")
    poses = generate(DEMO)
    files = {"Resources/separated.bytes":pack_activity(head, ac, config),
             "Editor/separated_parity.bytes":struct.pack("<4si", b"SPV1", len(poses)) +
             floats(quaternion(torch.from_numpy(poses)), (len(poses),16,4))}
    with TemporaryDirectory(dir=OUT) as d:
        from pathlib import Path
        for key, data in files.items():
            asset = ASSETS/key
            if not asset.exists() or asset.read_bytes() != data:
                tmp = Path(d)/asset.name
                tmp.write_bytes(data)
                tmp.replace(asset)
            print(key, len(data), file_hash(asset))


if __name__ == "__main__":
    main()
