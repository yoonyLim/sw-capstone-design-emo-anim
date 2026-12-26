"""Generate an offline BVH from one WAV. No source motion or test annotation is needed."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.spatial.transform import Rotation
import torch

from limb_training.config import PROJECT_ROOT
from limb_training.emotion_inputs import DEFAULT_DIR, encode_wav
from limb_training.geometry import forward_kinematics, rotation_6d_to_matrix
from limb_training.speech_features import FPS, speech_features
from limb_training.speech_pairs import JOINTS
from limb_training.train_audio_condition import EMOTIONS, as_float
from limb_training.train_emotional_direct import ROOT, WIDTH, load, predict
from preprocessing.motion import local_quaternions, quaternion_to_6d, read_motion


def rotations_from_wav(path, root=ROOT, mode="embedding", label=None, directory=DEFAULT_DIR):
    """Return [T,16,6] in the same feature convention as the numerical evaluation."""
    if (mode == "oracle") != (label is not None):
        raise ValueError("Provide an explicit emotion only for the label-conditioned model")
    net, ck = load(root / mode / "best.pt", directory)
    if ck["settings"]["condition"] != mode:
        raise ValueError("Checkpoint condition mismatch")
    rate, samples = wavfile.read(path)
    features = speech_features(as_float(samples), rate)
    code = np.zeros(WIDTH, dtype=np.float32)
    if mode == "embedding":
        code[:] = encode_wav(path, directory) / np.sqrt(WIDTH)
    elif mode == "oracle":
        code[EMOTIONS.index(label)] = 1.
    return predict(net, ck, features, code).reshape(-1, len(JOINTS), 6)


def hierarchy(joints, index=0, prefix=""):
    """Write only the metadata of the fixed canonical rig."""
    joint = joints[index]
    kind = "ROOT" if index == 0 else "JOINT"
    lines = [prefix + kind + " " + joint["name"], prefix + "{"]
    inner = prefix + "  "
    lines += [inner + "OFFSET " + " ".join(map(str, joint["offset"])),
              inner + f"CHANNELS {len(joint['channels'])} " + " ".join(joint["channels"])]
    for child, item in enumerate(joints):
        if item["parent"] == index:
            lines.extend(hierarchy(joints, child, inner))
    for offset in joint["end_sites"]:
        lines.extend([inner + "End Site", inner + "{", inner + "  OFFSET " + " ".join(map(str, offset)),
                      inner + "}"])
    return lines + [prefix + "}"]


def save_bvh(poses, output, joint_indices=JOINTS):
    rig = json.loads((PROJECT_ROOT / "assets/skeletons/beat_skeleton.json").read_text())
    joints = rig["joints"]
    if (not len(poses) or poses.shape[1:] != (len(joint_indices), 6) or not np.isfinite(poses).all()
            or not joint_indices or len(set(joint_indices)) != len(joint_indices)
            or min(joint_indices) <= 0 or max(joint_indices) >= len(joints)):
        raise ValueError("Expected finite local rotations and unique non-root joint IDs")
    r = rotation_6d_to_matrix(torch.as_tensor(poses, dtype=torch.float64)).numpy()
    # Fixed root and rest pose for any unspecified joints.
    parents = [joint["parent"] for joint in joints]
    offsets = torch.tensor([joint["offset"] for joint in joints], dtype=torch.float64)
    pos = forward_kinematics(torch.eye(3, dtype=torch.float64).expand(1, 1, len(joints), 3, 3), offsets, parents)
    values = np.zeros((len(poses), rig["channel_count"]))
    values[:, 1] = -pos[0, 0, :, 1].min().item()
    for col, idx in enumerate(joint_indices):
        joint = joints[idx]
        start = joint["channel_start"]
        order = "".join(ch[0] for ch in joint["channels"] if ch.endswith("rotation"))
        values[:, start:start+3] = Rotation.from_matrix(r[:, col]).as_euler(order, degrees=True)
    lines = ["HIERARCHY", *hierarchy(joints), "MOTION", f"Frames: {len(poses)}", f"Frame Time: {1/FPS:.12f}"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
        np.savetxt(handle, values, fmt="%.7f")
    header, channels = read_motion(output)
    if header["skeleton"]["skeleton_signature"] != rig["skeleton_signature"]:
        raise ValueError("BVH skeleton differs from the evaluation rig")
    quats, _ = local_quaternions(header["skeleton"], channels)
    expected = r[..., :2, :].reshape(len(r), len(joint_indices), 6)
    np.testing.assert_allclose(quaternion_to_6d(quats)[:, joint_indices], expected, atol=2e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("audio", "oracle", "embedding"), default="embedding")
    parser.add_argument("--emotion", choices=EMOTIONS)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--conditions", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".bvh" or args.output.exists():
        parser.error("Use a new BVH output path")
    torch.set_num_threads(4)
    motion = rotations_from_wav(args.wav, args.run_dir, args.mode, args.emotion, args.conditions)
    save_bvh(motion, args.output)
    print(f"Verified {args.mode} motion, {len(motion)} frames at {FPS} Hz in {args.output}")
