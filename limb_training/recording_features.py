"""Canonical motion features for recording-level emotion probes."""

import torch
from torch import nn
from torch.nn import functional as F

from limb_training.geometry import forward_kinematics, rotation_6d_to_matrix


SUMMARY_STATISTICS = 8

UPPER_BODY = (
    "Spine3", "Neck", "Head", "HeadEnd",
    "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand",
)
LOWER_BODY = (
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
)
CHAINS = tuple((side + first, side + middle, side + last)
               for side in ("Left", "Right")
               for first, middle, last in (("Arm", "ForeArm", "Hand"), ("UpLeg", "Leg", "Foot")))
DIRECTION_PAIRS = (
    ("Hips", "Spine3"), ("Neck", "HeadEnd"),
    *((start, middle) for start, middle, end in CHAINS),
    *((middle, end) for start, middle, end in CHAINS),
)


class MotionFeatures(nn.Module):
    """Canonical pelvis-relative points and their derivatives in BVH axes.

    Uses the project reference skeleton for all recordings. Pelvis orientation
    and translation are absent, and finger motion and actor-specific offsets do
    not reach the classifier.
    """

    def __init__(self, skeleton, fps=60):
        super().__init__()
        joints = skeleton["joints"]
        names = {joint["name"]: index for index, joint in enumerate(joints)}
        root = names["Hips"]
        if fps <= 0 or root != 0 or joints[root]["parent"] != -1:
            raise ValueError("Expected positive FPS and a BEAT skeleton rooted at Hips")
        if any(joint["parent"] < 0 or joint["parent"] >= index for index, joint in enumerate(joints[1:], 1)):
            raise ValueError("BEAT skeleton requires exactly one root and parents preceding their children")
        self.joint_count = len(joints)
        self.fps = float(fps)
        self.velocity_radius = max(1, round(fps * 0.05))

        point_names = UPPER_BODY + LOWER_BODY
        fk_indices = {root}
        for name in point_names:
            index = names[name]
            while index not in fk_indices:
                fk_indices.add(index)
                index = joints[index]["parent"]
        fk_indices = sorted(fk_indices)
        local = {joints[index]["name"]: local_index for local_index, index in enumerate(fk_indices)}
        local_by_global = {global_index: local_index for local_index, global_index in enumerate(fk_indices)}
        self.parents = [-1] + [local_by_global[joints[index]["parent"]] for index in fk_indices[1:]]

        offsets = torch.tensor([joints[index]["offset"] for index in fk_indices], dtype=torch.float32)
        # Fixed scale in torso lengths, independent of the source's BVH units.
        torso_length = offsets[[local[name] for name in ("Spine", "Spine1", "Spine2", "Spine3", "Neck", "Neck1", "Head")]].norm(dim=-1).sum()
        if not torch.isfinite(torso_length) or torso_length <= 0:
            raise ValueError("Canonical skeleton torso length must be positive and finite")
        offsets = offsets / torso_length
        offsets[0] = 0
        self.register_buffer("offsets", offsets)
        self.register_buffer("rotation_indices", torch.tensor(fk_indices[1:]))
        self.register_buffer("point_indices", torch.tensor([local[name] for name in point_names]))
        self.register_buffer("direction_starts", torch.tensor([local[start] for start, _ in DIRECTION_PAIRS]))
        self.register_buffer("direction_ends", torch.tensor([local[end] for _, end in DIRECTION_PAIRS]))
        self.register_buffer("reach_origins", torch.tensor([local[start] for start, _, _ in CHAINS]))
        self.register_buffer("reach_targets", torch.tensor([local[end] for _, _, end in CHAINS]))
        self.wrists = (local["LeftHand"], local["RightHand"])
        self.channels = 5 * len(point_names) + 3 * len(DIRECTION_PAIRS) + 2 * len(CHAINS) + 1
        # Speed and acceleration are the final two groups of channels.
        first_speed = self.channels - 2 * len(point_names)
        self.register_buffer("upper_body_speed_indices", torch.arange(first_speed, first_speed + len(UPPER_BODY)))

    def derivative(self, values):
        frames = values.shape[1]
        indices = torch.arange(frames, device=values.device)
        lower = (indices - self.velocity_radius).clamp_min(0)
        upper = (indices + self.velocity_radius).clamp_max(frames - 1)
        delta = values.index_select(1, upper) - values.index_select(1, lower)
        return delta * (self.fps / (upper - lower).clamp_min(1))[None, :, None, None]

    def forward(self, motion):
        if motion.ndim != 4 or motion.shape[2:] != (self.joint_count, 6) or motion.shape[1] < 2:
            raise ValueError(f"Expected motion shaped [batch,time>1,{self.joint_count},6]")
        rotations = rotation_6d_to_matrix(motion.index_select(2, self.rotation_indices).float())
        identity = torch.eye(3, device=rotations.device, dtype=rotations.dtype).expand(*rotations.shape[:2], 1, 3, 3)
        points = forward_kinematics(torch.cat((identity, rotations), dim=2), self.offsets, self.parents)
        xyz = points.index_select(2, self.point_indices)
        direction = F.normalize(points.index_select(2, self.direction_ends)
                                - points.index_select(2, self.direction_starts), dim=-1, eps=1e-6)
        begin = 2
        middle = begin + len(CHAINS)
        bend = (direction[:, :, begin:middle] * direction[:, :, middle:]).sum(-1)
        reach = (points.index_select(2, self.reach_targets)
                 - points.index_select(2, self.reach_origins)).norm(dim=-1)
        spread = (points[:, :, self.wrists[0]] - points[:, :, self.wrists[1]]).norm(dim=-1, keepdim=True)
        velocity = self.derivative(xyz)
        return torch.cat((xyz.flatten(2), direction.flatten(2), bend, reach, spread,
                          velocity.norm(dim=-1), self.derivative(velocity).norm(dim=-1)), dim=-1)


def summarize_motion(features):
    """Fixed-size differentiable summaries, independent of recording length."""
    values = features.float()
    quantiles = torch.quantile(values, values.new_tensor([0.1, 0.5, 0.9]), dim=1)
    delta = values[:, 1:] - values[:, :-1]
    spread = (values.var(dim=1, unbiased=False) + 1e-6).sqrt()
    delta_rms = (delta.square().mean(1) + 1e-6).sqrt()
    delta_90 = torch.quantile(delta.abs(), 0.9, dim=1)
    return torch.cat((values.mean(1), spread, *quantiles.unbind(0), delta.abs().mean(1), delta_rms, delta_90), dim=-1)
