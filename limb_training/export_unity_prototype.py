"""Pack the verified BEAT style comparison for the Unity prototype."""

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.style_controls import CAP_DEGREES, FIT_VERSION, EmpiricalStyle
from preprocessing.audio import read_wav_header
from preprocessing.motion import local_quaternions, quaternion_to_6d, read_motion


DEFAULT_COMPARISON = PROJECT_ROOT / "runs/limb_style_controls_20261212/blender/comparison.json"
DEFAULT_CHECKPOINT = DEFAULT_COMPARISON.parent.parent / "style_controls.pt"
GROUPS = ("torso", "left_arm", "right_arm", "left_leg", "right_leg")
STYLES = ("expansive", "subdued")
AXES = np.array([1, 1, -1], dtype=np.float32)
QUATERNION_AXES = np.array([-1, -1, 1, 1], dtype=np.float32)
PARITY_MAX_ANGLE = 0.15


def unpack_motion(path, frames, fps):
    header, motion = read_motion(path)
    if header["frames"] != frames or abs(header["fps"] - fps) > 1e-5:
        raise ValueError(f"Mismatched clip timing in {path}")
    quaternions, root = local_quaternions(header["skeleton"], motion)
    return header["skeleton"], quaternions, root


def angular_distance(a, b):
    first = Rotation.from_quat(a.reshape(-1, 4))
    second = Rotation.from_quat(b.reshape(-1, 4))
    return np.rad2deg((first.inv() * second).magnitude()).reshape(a.shape[:-1])


def runtime_quaternions(quaternions):
    # A Z reflection leaves rotations proper. Quaternion vector components are
    # axial vectors, so the X and Y components change sign under this reflection.
    return np.asarray(quaternions * QUATERNION_AXES, dtype="<f4")


def read_compare_inputs(comparison, checkpoint, group_path):
    detail = json.loads(comparison.read_text(encoding="utf-8"))
    profile = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (detail["phase"] != "empirical_body_style_control" or detail["split"] != "beat_validation"
            or detail["smoke_run"] or detail["checkpoint_sha256"] != file_hash(checkpoint)
            or profile["version"] != FIT_VERSION or not profile["quality_passed"]
            or detail["baseline_sha256"] != profile["baseline_sha256"]
            or detail["label_index_sha256"] != profile["label_sha256"]["validation"]):
        raise ValueError("Comparison and fitted validation checkpoint do not agree")
    if detail["strength"] != 1.0 or any(detail["part_strengths"].get(part) != 1.0 for part in GROUPS):
        raise ValueError("Endpoint parity requires a full-strength comparison of both arms")
    frames, fps, scale = detail["frames"], detail["fps"], detail["bvh_scale_for_blender"]
    if frames < 2 or not math.isfinite(fps) or fps <= 0 or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid motion timing or scale")
    skeleton, original, root = unpack_motion(comparison.parent / "ground_truth.bvh", frames, fps)
    reference, reconstructed, baseline_root = unpack_motion(comparison.parent / "reconstruction.bvh", frames, fps)
    if not np.array_equal(baseline_root, root) or reference["skeleton_signature"] != skeleton["skeleton_signature"]:
        raise ValueError("Original and reconstruction differ in skeleton or root coordinates")
    variants = {}
    for name in STYLES:
        # The report may be moved with the comparison. Read sibling files only.
        filename = Path(detail["target_emotions"][name]["file"]).name
        variant_skeleton, quaternions, variant_root = unpack_motion(comparison.parent / filename, frames, fps)
        if not np.array_equal(variant_root, root) or variant_skeleton["skeleton_signature"] != skeleton["skeleton_signature"]:
            raise ValueError(f"The {name} endpoint differs in skeleton or root coordinates")
        variants[name] = quaternions
    audio_path = comparison.parent / "audio.wav"
    audio = read_wav_header(audio_path)
    if abs(audio["samples"] - round(frames * audio["sample_rate"] / fps)) > 1:
        raise ValueError("Comparison audio does not match the motion duration")
    mapping = json.loads(group_path.read_text(encoding="utf-8"))
    if mapping["topology_signature"] != skeleton["topology_signature"] or set(mapping["parts"]) != set(GROUPS):
        raise ValueError("The body part map does not match the exported skeleton")
    joints = len(skeleton["joints"])
    body_groups = {index: order for order, name in enumerate(GROUPS) for index in mapping["parts"][name]["output_indices"]}
    flat_indices = [index for part in mapping["parts"].values() for index in part["output_indices"]]
    if sorted(flat_indices) != list(range(joints)) or set(profile["groups"]) != {"left_arm", "right_arm"}:
        raise ValueError("Invalid joint or control coverage")
    controlled = {index for indices in profile["groups"].values() for index in indices}
    if any(body_groups[index] != GROUPS.index(name) for name, indices in profile["groups"].items() for index in indices):
        raise ValueError("A style-controlled joint is outside its assigned arm")
    gains = [profile["factors"][style][side] for style in STYLES for side in ("left_arm", "right_arm")]
    if any(not math.isfinite(gain) or gain <= 0 for gain in gains):
        raise ValueError("Invalid style gains")
    return (detail, profile, mapping["parts"], skeleton, frames, fps, scale, root, original, reconstructed,
            variants, audio_path, body_groups, controlled, gains)


def export(comparison, checkpoint, group_path, output):
    (detail, profile, parts, skeleton, frames, fps, scale, root, original, reconstructed,
     variants, audio_path, body_groups, controlled, gains) = read_compare_inputs(comparison, checkpoint, group_path)
    joints = len(skeleton["joints"])
    base = torch.from_numpy(quaternion_to_6d(reconstructed)).unsqueeze(0)
    # Average the two original 6D rows, then project the result to SO(3), as in EmpiricalStyle.apply.
    centers = rotation_6d_to_matrix(base.mean(1))[0].numpy()
    centers_xyzw = runtime_quaternions(Rotation.from_matrix(centers).as_quat())
    style_model = EmpiricalStyle(SimpleNamespace(joints=joints, parts=parts), {}, profile)
    deviations = {}
    for name, parity in variants.items():
        matrices = rotation_6d_to_matrix(style_model.apply(base, name)[0]).numpy()
        output_rotations = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat().reshape(frames, joints, 4)
        deviations[name] = float(angular_distance(output_rotations, parity).max())
        if deviations[name] > PARITY_MAX_ANGLE:
            raise ValueError(f"The Python {name} gain no longer reproduces the checked endpoint")

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".unity_export_", dir=output.parent) as working:
        staging = Path(working)
        with (staging / "motion.bytes").open("wb") as handle:
            handle.write(struct.pack("<4siiff", b"EMO1", frames, joints, fps, CAP_DEGREES))
            for index, joint in enumerate(skeleton["joints"]):
                if not (-1 if index == 0 else 0) <= joint["parent"] < index:
                    raise ValueError("Expected one root followed by parent-first joints")
                offsets = np.asarray(joint["offset"]) * scale * AXES
                handle.write(struct.pack("<iBB3f4f", joint["parent"], body_groups[index], int(index in controlled),
                                         *offsets, *centers_xyzw[index]))
            handle.write(struct.pack("<4f", *gains))
            comparable = np.concatenate((runtime_quaternions(original), runtime_quaternions(reconstructed)), axis=-1)
            records = np.concatenate((root * scale * AXES, comparable.reshape(frames, -1)), axis=1)
            handle.write(np.asarray(records, dtype="<f4").tobytes())
        selected = np.unique(np.rint(np.linspace(0, frames - 1, min(97, frames))).astype(int))
        endpoints = np.concatenate(tuple(runtime_quaternions(variants[name][selected]) for name in STYLES), axis=-1)
        with (staging / "motion_parity.bytes").open("wb") as handle:
            handle.write(struct.pack("<4sii", b"EVP1", len(selected), joints))
            for frame, expected in zip(selected, endpoints):
                handle.write(struct.pack("<i", frame))
                handle.write(expected.tobytes())
        shutil.copyfile(audio_path, staging / "comparison_audio.wav")
        for filename in ("motion.bytes", "motion_parity.bytes", "comparison_audio.wav"):
            (staging / filename).replace(output / filename)
    return {"recording": detail["recording_id"], "frames": frames, "joints": joints, "fps": fps,
            "style_gains": gains, "maximum_python_endpoint_error_degrees": deviations,
            "parity_frames": len(selected), "controlled_joints": len(controlled), "resources": str(output.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--parts", type=Path, default=PROJECT_ROOT / "assets/skeletons/body_parts.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "unity/EmoAnimLab/Assets/Resources")
    args = parser.parse_args()
    torch.set_num_threads(3)
    print(json.dumps(export(args.comparison, args.checkpoint, args.parts, args.output), indent=2))


if __name__ == "__main__":
    main()
