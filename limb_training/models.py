import torch
from torch import nn
import torch.nn.functional as F


class TemporalEncoder(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(inputs, width, 5, padding=2), nn.GroupNorm(4, width), nn.SiLU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.GroupNorm(4, width), nn.SiLU(),
            nn.Conv1d(width, width, 5, stride=2, padding=2), nn.GroupNorm(4, width), nn.SiLU())

    def forward(self, values):
        return self.layers(values)


class PartDecoder(nn.Module):
    def __init__(self, width, joints):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv1d(width * 2, width, 3, padding=1), nn.SiLU(),
                                    nn.Conv1d(width, width, 3, padding=1), nn.SiLU())
        self.output = nn.Conv1d(width, joints * 6, 1)
        nn.init.normal_(self.output.weight, std=0.001)
        with torch.no_grad():
            self.output.bias.copy_(torch.tensor([1., 0., 0., 0., 1., 0.]).repeat(joints))

    def forward(self, code, shared, frames):
        features = self.layers(torch.cat((code, shared), dim=1))
        features = F.interpolate(features, size=frames, mode="linear", align_corners=False)
        return self.output(features)


class LimbAutoencoder(nn.Module):
    """Five-part temporal bottleneck with shared torso/root-velocity context.

    This is a reconstruction baseline, not an implementation of Motion Puzzle's
    style network. No input-to-output residual bypass and no emotion conditioning.
    """
    def __init__(self, body_parts, stats, width=32):
        super().__init__()
        if width < 4 or width % 4:
            raise ValueError("width must be a positive multiple of four")
        self.parts = body_parts["parts"]
        all_outputs = [i for part in self.parts.values() for i in part["output_indices"]]
        self.joints = len(all_outputs)
        if sorted(all_outputs) != list(range(self.joints)):
            raise ValueError("Part outputs must cover each joint exactly once")
        for name in ("rotations_6d_mean", "rotations_6d_std", "root_velocity_mean", "root_velocity_std"):
            self.register_buffer(name, torch.as_tensor(stats[name], dtype=torch.float32))
        if self.rotations_6d_mean.shape != (self.joints, 6) or not torch.all(self.rotations_6d_std > 0):
            raise ValueError("Invalid normalization shape/std")
        torso_count = len(self.parts["torso"]["output_indices"])
        self.shared_encoder = TemporalEncoder(torso_count * 6 + 3, width)
        self.encoders, self.decoders = nn.ModuleDict(), nn.ModuleDict()
        for name, part in self.parts.items():
            inputs = list(dict.fromkeys(part["output_indices"] + part["context_indices"]))
            self.register_buffer(name + "_inputs", torch.tensor(inputs, dtype=torch.long))
            self.register_buffer(name + "_outputs", torch.tensor(part["output_indices"], dtype=torch.long))
            self.encoders[name] = TemporalEncoder(len(inputs) * 6, width)
            self.decoders[name] = PartDecoder(width, len(part["output_indices"]))

    @staticmethod
    def flatten(values):
        return values.flatten(2).transpose(1, 2)

    def encode(self, motion, root_velocity):
        """Return the shared context and one independent code per body part."""
        if motion.ndim != 4 or motion.shape[2:] != (self.joints, 6):
            raise ValueError("Expected [batch,time,joints,6]")
        normalized = (motion - self.rotations_6d_mean) / self.rotations_6d_std
        root = (root_velocity - self.root_velocity_mean) / self.root_velocity_std
        torso = normalized.index_select(2, self.torso_outputs)
        shared = self.shared_encoder(torch.cat((self.flatten(torso), root.transpose(1, 2)), dim=1))
        codes = {"shared": shared}
        for name in self.parts:
            values = normalized.index_select(2, getattr(self, name + "_inputs"))
            codes[name] = self.encoders[name](self.flatten(values))
        return codes

    def decode(self, codes, frames):
        shared = codes["shared"]
        result = self.rotations_6d_mean.new_zeros((len(shared), frames, self.joints, 6))
        for name in self.parts:
            part_output = self.decoders[name](codes[name], shared, frames)
            part_output = part_output.transpose(1, 2).reshape(len(shared), frames, -1, 6)
            result = result.index_copy(2, getattr(self, name + "_outputs"), part_output.to(result.dtype))
        return result

    def forward(self, motion, root_velocity):
        return self.decode(self.encode(motion, root_velocity), motion.shape[1])
