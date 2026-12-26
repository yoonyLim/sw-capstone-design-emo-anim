import torch
from limb_training.geometry import rotation_6d_to_matrix, forward_kinematics, angular_error_degrees


def part_average(values, parts):
    return torch.stack([values.index_select(2, torch.tensor(p["output_indices"], device=values.device)).mean()
                        for p in parts.values()]).mean()


def reconstruction_loss(predicted, target, offsets, parents, parts, fps, weights):
    # Geometry is computed in float32 even when convolutions use FP16.
    predicted, target = predicted.float(), target.float()
    pred_matrix, target_matrix = rotation_6d_to_matrix(predicted), rotation_6d_to_matrix(target)
    pred_positions = forward_kinematics(pred_matrix, offsets.float(), parents)
    target_positions = forward_kinematics(target_matrix, offsets.float(), parents)
    components = {
        "rotation": part_average((pred_matrix - target_matrix).square().mean((-1, -2)), parts),
        "feature": part_average((predicted - target).square().mean(-1), parts),
        "position": part_average((pred_positions - target_positions).abs().mean(-1), parts),
        "velocity": part_average(((pred_positions[:, 1:] - pred_positions[:, :-1]) * fps -
                                  (target_positions[:, 1:] - target_positions[:, :-1]) * fps).abs().mean(-1), parts),
    }
    total = sum(components[name] * weights[name] for name in components)
    return total, components


@torch.no_grad()
def reconstruction_metrics(predicted, target, offsets, parents, parts):
    pred_matrix, target_matrix = rotation_6d_to_matrix(predicted.float()), rotation_6d_to_matrix(target.float())
    angles = angular_error_degrees(pred_matrix, target_matrix)
    positions = (forward_kinematics(pred_matrix, offsets, parents) - forward_kinematics(target_matrix, offsets, parents)).norm(dim=-1)
    metrics = {}
    for name, part in parts.items():
        indices = torch.tensor(part["output_indices"], device=predicted.device)
        metrics[name + "_angle_deg"] = angles.index_select(2, indices).mean().item()
        metrics[name + "_position_m"] = positions.index_select(2, indices).mean().item()
    return metrics
