"""BVH -> local SO(3) rotations -> row-based continuous 6D features."""
import numpy as np
from scipy.spatial.transform import Rotation
from preprocessing.skeleton import read_bvh_header


def read_motion(path, max_frames=None):
    header = read_bvh_header(path)
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip().startswith("Frame Time:"):
                break
        values = np.loadtxt(handle, dtype=np.float32, ndmin=2, max_rows=max_frames)
    expected = min(header["frames"], max_frames) if max_frames else header["frames"]
    if values.shape != (expected, header["skeleton"]["channel_count"]):
        raise ValueError(f"Frame/channel mismatch: {path}: declared {(expected, header['skeleton']['channel_count'])}, actual {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite motion values: {path}")
    return header, values


def local_quaternions(skeleton, values):
    groups = {}
    root_translation = np.zeros((len(values), 3), dtype=np.float32)
    quaternions = np.empty((len(values), len(skeleton["joints"]), 4), dtype=np.float32)
    for index, joint in enumerate(skeleton["joints"]):
        channels = joint["channels"]
        rotation_channels = [c for c in channels if c.endswith("rotation")]
        order = "".join(c[0] for c in rotation_channels)
        if len(order) != 3 or set(order) != set("XYZ"):
            raise ValueError(f"Expected three rotation axes: {joint['name']}")
        indices = [joint["channel_start"] + channels.index(c) for c in rotation_channels]
        groups.setdefault(order, []).append((index, indices))
        for offset, channel in enumerate(channels):
            if channel.endswith("position"):
                if joint["parent"] != -1:
                    raise ValueError("Non-root translation requires a different representation")
                root_translation[:, "XYZ".index(channel[0])] = values[:, joint["channel_start"] + offset]
    for order, group in groups.items():
        joint_indices = [item[0] for item in group]
        columns = np.array([item[1] for item in group])
        angles = values[:, columns]
        quats = Rotation.from_euler(order, angles.reshape(-1, 3), degrees=True).as_quat()
        quaternions[:, joint_indices] = quats.reshape(len(values), len(group), 4)
    return quaternions, root_translation


def resample(quaternions, translation, source_dt, target_fps):
    """Shortest-path quaternion SLERP at fixed physical timestamps."""
    if source_dt <= 0 or target_fps <= 0 or len(quaternions) < 2:
        raise ValueError("Need at least two frames and positive rates")
    count = int(np.floor((len(quaternions) - 1) * source_dt * target_fps + 1e-7)) + 1
    times = np.arange(count, dtype=np.float64) / target_fps
    position = times / source_dt
    first = np.minimum(position.astype(np.int64), len(quaternions) - 1)
    second = np.minimum(first + 1, len(quaternions) - 1)
    alpha = (position - first).astype(np.float32)
    q0, q1 = quaternions[first], quaternions[second]
    dot = (q0 * q1).sum(axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    denominator = np.maximum(np.sin(theta), 1e-7)
    blend = alpha[:, None, None]
    spherical = np.sin((1 - blend) * theta) / denominator * q0 + np.sin(blend * theta) / denominator * q1
    linear = (1 - blend) * q0 + blend * q1
    result = np.where(dot > 0.9995, linear, spherical)
    result /= np.linalg.norm(result, axis=-1, keepdims=True)
    root = translation[first] * (1 - alpha[:, None]) + translation[second] * alpha[:, None]
    return result.astype(np.float32), root.astype(np.float32)


def quaternion_to_6d(quaternions):
    matrices = Rotation.from_quat(quaternions.reshape(-1, 4)).as_matrix()
    # First two ROWS; decoder stacks orthonormal vectors as ROWS too.
    return matrices[:, :2, :].reshape(*quaternions.shape[:-1], 6).astype(np.float32)


def preprocess(path, reference_topology, target_fps, unit_scale, max_frames=None):
    if unit_scale <= 0:
        raise ValueError("unit_scale must be positive")
    header, values = read_motion(path, max_frames)
    skeleton = header["skeleton"]
    if skeleton["topology_signature"] != reference_topology:
        raise ValueError("Skeleton topology/channels differ; retarget before preparing canonical caches")
    quaternions, translation = local_quaternions(skeleton, values)
    quaternions, translation = resample(quaternions, translation * unit_scale, header["frame_time"], target_fps)
    features = quaternion_to_6d(quaternions)
    velocity = np.zeros_like(translation)
    velocity[1:] = np.diff(translation, axis=0) * target_fps
    offsets = np.array([j["offset"] for j in skeleton["joints"]], dtype=np.float32) * unit_scale
    if any(not np.isfinite(array).all() for array in (features, translation, velocity, offsets)):
        raise ValueError(f"Nonfinite prepared features: {path}")
    return header, {"rotations_6d": features, "root_translation": translation,
                    "root_velocity": velocity, "offsets": offsets}, len(values)
