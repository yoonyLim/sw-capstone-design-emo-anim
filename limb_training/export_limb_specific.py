"""Pack the seed-2026 limb model and an independent demo fixture for Unity."""

from io import BytesIO
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import torch
from torch import nn

from limb_training import limb_specific
from limb_training.config import file_hash
from limb_training.export_direct_speech import ASSETS, DEMO, quaternion
from limb_training.export_emotion_unity import floats, pack_encoder
from limb_training.export_separated import pack_activity
from limb_training.speech_latents import PARTS, WIDTH
from limb_training.speech_pairs import JOINTS


def _conv(stream, layer, inputs, outputs, rows=slice(None)):
    """DirectSpeech.Layer layout, optionally retaining selected decoder output rows."""
    if (not isinstance(layer, nn.Conv1d) or layer.in_channels != inputs or layer.bias is None
            or layer.groups != 1 or layer.stride != (1,) or layer.padding_mode != "zeros"):
        raise ValueError("Unsupported temporal convolution")
    width, dilation = layer.kernel_size[0], layer.dilation[0]
    if width % 2 == 0 or layer.padding != (dilation * (width // 2),):
        raise ValueError("Expected centered temporal padding")
    stream.write(struct.pack("<iii", outputs, width, dilation))
    stream.write(floats(layer.weight[rows], (outputs, inputs, width)))
    stream.write(floats(layer.bias[rows], (outputs,)))


def pack_limb(net, ck, params):
    if (PARTS != ("shared", "torso", "right_arm", "left_arm", "right_leg", "left_leg")
            or WIDTH != 32 or len(net.audio) != 13
            or any(not isinstance(layer, nn.ReLU) for layer in net.audio[1::2])):
        raise ValueError("Unexpected LMB1 code layout or audio backbone")
    out = BytesIO()
    out.write(struct.pack("<4si", b"LMB1", 7))
    out.write(floats(ck["xm"], (12,)))
    out.write(floats(ck["xs"], (12,), positive=True))
    for i, layer in enumerate(net.audio[::2]):
        _conv(out, layer, 12 if i == 0 else 64, 192 if i == 6 else 64)
    out.write(floats(net.zm, (192,)))
    out.write(floats(net.zs, (192,), positive=True))
    out.write(floats([params["gain"]], (1,), positive=True))
    out.write(floats(params["scale"], (160, 64)))
    out.write(floats(params["shift"], (160, 64)))
    # Select output rows by joint ID. Root, fingers and legs stay at rest in the player.
    for part, joints in zip(PARTS[1:4], (JOINTS[:8], JOINTS[8:12], JOINTS[12:])):
        index = ck["settings"]["parts"][part]["output_indices"]
        rows = [6 * index.index(joint) + k for joint in joints for k in range(6)]
        decoder = net.decoders[part]
        if len(decoder.layers) != 4 or any(not isinstance(m, nn.SiLU) for m in decoder.layers[1::2]):
            raise ValueError("Unexpected Autoencoder decoder")
        _conv(out, decoder.layers[0], 64, 32)
        _conv(out, decoder.layers[2], 32, 32)
        _conv(out, decoder.output, 32, len(rows), rows)
    return out.getvalue()


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    net, ck, previous, control, params = limb_specific.load(2026)
    if ((ASSETS / "Resources/separated.bytes").read_bytes() != pack_activity(*previous[2:], control)
            or (ASSETS / "Resources/emotion_encoder.bytes").read_bytes() != pack_encoder()):
        raise ValueError("Re-export the matching emotion and activity assets before LMB1")
    poses = limb_specific.generate(DEMO, seed=2026)
    fixture = struct.pack("<4si", b"LPV1", len(poses))
    fixture += floats(quaternion(torch.from_numpy(poses)), (len(poses), 16, 4))
    files = {"Resources/limb_specific.bytes": pack_limb(net, ck, params),
             "Editor/limb_specific_parity.bytes": fixture}
    with TemporaryDirectory(dir=limb_specific.ROOT) as directory:
        for name, data in files.items():
            asset = ASSETS / name
            if not asset.exists() or asset.read_bytes() != data:
                temp = Path(directory) / asset.name
                temp.write_bytes(data)
                temp.replace(asset)
            print(name, len(data), file_hash(asset))


if __name__ == "__main__":
    main()
