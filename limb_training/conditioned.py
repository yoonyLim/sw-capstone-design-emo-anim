"""Bounded per-part emotion adapters for the frozen BEAT reconstruction model."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from limb_training.config import file_hash
from limb_training.dataset import load_stats
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.models import LimbAutoencoder


def load_baseline(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["smoke_run"]:
        raise ValueError("Emotion conditioning requires a full reconstruction checkpoint")
    root = Path(checkpoint["cache_root"])
    if (file_hash(root / "train_stats.npz") != checkpoint["stats_sha256"] or
            file_hash(root / "beat_train.jsonl") != checkpoint["train_index_sha256"]):
        raise ValueError("Reconstruction cache or statistics differ from the checkpoint")
    model = LimbAutoencoder(checkpoint["body_parts"], load_stats(root),
                            checkpoint["config"]["training"]["limb_channels"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval().requires_grad_(False), checkpoint


class ConditionedMotion(nn.Module):
    def __init__(self, baseline, classes=8, limit=0.15, reference_channels=0):
        super().__init__()
        self.baseline = baseline.eval().requires_grad_(False)
        self.baseline_window = None
        self.classes = classes
        self.limit = limit
        self.reference_channels = reference_channels
        self.adapters = nn.ModuleDict()
        for name, part in baseline.parts.items():
            channels = len(part["output_indices"]) * 6
            adapter = nn.Sequential(nn.Conv1d(channels + classes * 2 + reference_channels, 48, 5, padding=2),
                                    nn.SiLU(), nn.Conv1d(48, 48, 5, padding=2),
                                    nn.SiLU(), nn.Conv1d(48, channels, 1))
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)
            self.adapters[name] = adapter

    def apply_to_baseline(self, base, source_emotion, target_emotion, part_strengths=None, neutral_reference=None):
        if part_strengths is not None and part_strengths.shape != (len(self.adapters),):
            raise ValueError("Expected a strength for each part in model.adapters order")
        labels = torch.cat([F.one_hot(ids, self.classes) for ids in (source_emotion, target_emotion)], dim=1)
        labels = labels.to(base.dtype)
        if self.reference_channels:
            if neutral_reference is None or neutral_reference.shape != (base.shape[0], self.reference_channels):
                raise ValueError("A normalized neutral reference is required for each motion clip")
            labels = torch.cat((labels, neutral_reference.to(device=base.device, dtype=base.dtype)), dim=1)
        elif neutral_reference is not None:
            raise ValueError("This checkpoint has no neutral-reference inputs")
        labels = labels.unsqueeze(-1).expand(-1, -1, base.shape[1])
        active = (source_emotion != target_emotion).to(base.dtype).view(-1, 1, 1, 1)
        result = base
        for index, (name, adapter) in enumerate(self.adapters.items()):
            joints = getattr(self.baseline, name + "_outputs")
            part = base.index_select(2, joints)
            delta = adapter(torch.cat((part.flatten(2).transpose(1, 2), labels), dim=1))
            delta = self.limit * delta.transpose(1, 2).reshape_as(part).tanh()
            strength = 1.0 if part_strengths is None else part_strengths[index]
            result = result.index_copy(2, joints, part + active * strength * delta)
        return result

    @torch.no_grad()
    def reconstruct(self, motion, root_velocity):
        if self.baseline_window is None or motion.shape[1] <= self.baseline_window:
            return self.baseline(motion, root_velocity)
        return torch.cat([self.baseline(clip, speed) for clip, speed in zip(
            motion.split(self.baseline_window, dim=1), root_velocity.split(self.baseline_window, dim=1))], dim=1)

    def forward(self, motion, root_velocity, source_emotion, target_emotion, part_strengths=None, neutral_reference=None):
        base = self.reconstruct(motion, root_velocity)
        return self.apply_to_baseline(base, source_emotion, target_emotion, part_strengths, neutral_reference)


class EmotionProbe(nn.Module):
    """Classify windows using rotations and their temporal changes, without speaker IDs."""

    def __init__(self, joints, classes, *, audit=False, joint_indices=None):
        super().__init__()
        self.audit = audit
        if joint_indices is not None:
            joints = len(joint_indices)
        self.register_buffer("joint_indices", None if joint_indices is None else torch.tensor(joint_indices))
        channels = joints * 6
        if audit:
            self.head = nn.Sequential(nn.Linear(channels * 4, 128), nn.LayerNorm(128), nn.SiLU(),
                                      nn.Dropout(0.20), nn.Linear(128, classes))
        else:
            self.temporal = nn.Sequential(nn.Conv1d(channels * 2, 64, 5, stride=2, padding=2),
                                          nn.GroupNorm(8, 64), nn.SiLU(),
                                          nn.Conv1d(64, 64, 5, stride=2, padding=2),
                                          nn.GroupNorm(8, 64), nn.SiLU())
            self.head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.20), nn.Linear(64, classes))

    def forward(self, motion):
        # Use the same rotation projection for real and generated windows.
        if self.joint_indices is not None:
            motion = motion.index_select(2, self.joint_indices)
        values = rotation_6d_to_matrix(motion.float())[..., :2, :].flatten(2)
        changes = (values[:, 1:] - values[:, :-1]) * 8
        if self.audit:
            stats = (values.mean(1), (values.var(1, unbiased=False) + 1e-6).sqrt(),
                     changes.abs().mean(1), (changes.square().mean(1) + 1e-6).sqrt())
            return self.head(torch.cat(stats, dim=1))
        values = torch.cat((values, F.pad(changes, (0, 0, 1, 0))), dim=-1)
        features = self.temporal(values.transpose(1, 2))
        return self.head(torch.cat((features.mean(2), features.amax(2)), dim=1))
