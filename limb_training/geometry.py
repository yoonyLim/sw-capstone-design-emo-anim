import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(features):
    """Six features are the first two matrix rows, not columns."""
    first, second = features[..., :3], features[..., 3:]
    x_axis = torch.zeros_like(first)
    x_axis[..., 0] = 1
    first = torch.where(first.norm(dim=-1, keepdim=True) > 1e-6, first, x_axis)
    b1 = F.normalize(first, dim=-1)
    orthogonal = second - (b1 * second).sum(dim=-1, keepdim=True) * b1
    fallback = F.one_hot(b1.abs().argmin(dim=-1), 3).to(features.dtype)
    fallback = fallback - (fallback * b1).sum(dim=-1, keepdim=True) * b1
    orthogonal = torch.where(orthogonal.norm(dim=-1, keepdim=True) > 1e-6, orthogonal, fallback)
    b2 = F.normalize(orthogonal, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def forward_kinematics(rotations, offsets, parents, root_translation=None):
    """Column-vector FK in source BVH axes, using each recording's offsets."""
    batch, frames, joints = rotations.shape[:3]
    if root_translation is None:
        root_translation = rotations.new_zeros(batch, frames, 3)
    if offsets.ndim == 2:
        offsets = offsets.unsqueeze(0).expand(batch, -1, -1)
    worlds, positions = [], []
    for index, parent in enumerate(parents):
        offset = offsets[:, index, :].unsqueeze(1).expand(-1, frames, -1)
        if parent == -1:
            worlds.append(rotations[:, :, index])
            positions.append(root_translation + offset)
        else:
            if parent >= index or parent < 0:
                raise ValueError("Parents must precede children; exactly one root is supported")
            worlds.append(worlds[parent] @ rotations[:, :, index])
            positions.append(positions[parent] + (worlds[parent] @ offset.unsqueeze(-1)).squeeze(-1))
    return torch.stack(positions, dim=2)


def angular_error_degrees(predicted, target):
    relative = predicted @ target.transpose(-1, -2)
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.acos(cosine.clamp(-1, 1)))
