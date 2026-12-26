"""Build Unity's speech-retrieval library from paired BEAT training recordings."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation
import torch

from limb_training.config import PROJECT_ROOT, file_hash, read_jsonl
from limb_training.dataset import load_stats
from limb_training.export_reconstruction import reconstruct_clip
from limb_training.export_unity_prototype import runtime_quaternions
from limb_training.geometry import forward_kinematics, rotation_6d_to_matrix
from limb_training.models import LimbAutoencoder
from limb_training.train_audio_condition import as_float


CHECKPOINT = PROJECT_ROOT / "runs/limb_reconstruction/last.pt"
OUTPUT = PROJECT_ROOT / "unity/EmoAnimLab/Assets/Resources/gesture_library.bytes"
REPORT = PROJECT_ROOT / "runs/audio_gestures/library.json"
SPEAKER = "9"
FPS, FRAMES, JOINTS = 60, 120, 75
WINDOW = 64
# BEAT's parent-first joint order. Both the root and the legs keep one stance.
WRISTS = [12, 39]
FIXED = [0, *range(63, JOINTS)]


def read_model():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cache = Path(checkpoint["cache_root"])
    config = checkpoint["config"]
    if (checkpoint["smoke_run"] or config["motion"]["target_fps"] != FPS
            or config["motion"]["window_frames"] != WINDOW
            or file_hash(cache / "beat_train.jsonl") != checkpoint["train_index_sha256"]
            or file_hash(cache / "train_stats.npz") != checkpoint["stats_sha256"]):
        raise ValueError("Expected the full 60 FPS reconstruction checkpoint and its training cache")
    model = LimbAutoencoder(checkpoint["body_parts"], load_stats(cache), config["training"]["limb_channels"])
    model.load_state_dict(checkpoint["model"])
    rows = [row for row in read_jsonl(cache / "beat_train.jsonl")
            if row["speaker_id"] == SPEAKER and "_0_" in row["variant_id"]]
    return model.eval(), checkpoint, rows


def find_candidates(row, parents):
    """Scan at 20 Hz, centering non-overlapping windows on local wrist speed peaks."""
    path = Path(row["cache_directory"])
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if metadata["recipe_id"] != row["recipe_id"] or metadata["frames"] != row["cache_frames"]:
        raise ValueError(f"Stale training cache for {row['recording_id']}")
    motion = np.load(path / "rotations_6d.npy")[::3].copy()
    offsets = torch.from_numpy(np.load(path / "offsets.npy"))
    rotations = rotation_6d_to_matrix(torch.from_numpy(motion))
    positions = forward_kinematics(rotations[None], offsets, parents)[0].numpy()
    wrists = positions[:, WRISTS]
    speed = np.linalg.norm(np.gradient(wrists, axis=0), axis=-1).mean(axis=1) * 20
    speed = gaussian_filter1d(speed, sigma=1.7)
    # Prefer relaxed hands at the sides, a balanced stance and an upright head.
    hand_distance = np.linalg.norm(wrists - [[-.24, 0, .08], [.24, 0, .08]], axis=-1).mean(axis=1)
    toe_gap = np.abs(positions[:, 68, 1] - positions[:, 74, 1])
    lean = np.linalg.norm(positions[:, 7, [0, 2]], axis=1)
    score = hand_distance + 2 * toe_gap + lean + speed
    rest = int(np.argmin(score[35:-35])) + 35
    rate, samples = wavfile.read(row["audio_path"])
    if rate != 16000:
        raise ValueError("Expected 16 kHz BEAT audio")
    samples = as_float(samples)
    candidates = []
    peaks, _ = find_peaks(speed, distance=40, prominence=.08)
    for peak in peaks:
        start, end = int(peak) - 20, int(peak) + 20
        if start < 15 or end + 15 > len(speed):
            continue
        # Avoid large root turns, sharp changes at the blend boundaries and
        # extreme leans that rely on the original lower-body movement.
        edges = (speed[start:start + 5].mean() + speed[end - 5:end].mean()) / 2
        if (edges > .6 * speed[peak] or speed[peak] > 1.6 or lean[start:end].max() > .10
                or rotations[start:end, 0, 2, 2].min() < .90):
            continue
        segment = samples[start * 800:end * 800].reshape(20, 1600)
        envelope = 10 * np.log10(np.maximum(np.mean(segment ** 2, axis=1), 1e-10))
        if envelope[7:13].max() < -35:
            continue
        candidates.append((float(speed[start:end].mean()), row, 3 * start, envelope))
    return (float(score[rest]), row, rest * 3), candidates


def reconstruct(model, row, start, frames):
    # Give the selected frames full context on both sides of the crop.
    directory = Path(row["cache_directory"])
    pad = WINDOW // 2
    region = slice(start - pad, start + frames + pad)
    inputs = [torch.from_numpy(np.load(directory / name, mmap_mode="r")[region].copy())
              for name in ("rotations_6d.npy", "root_velocity.npy")]
    reconstructed = reconstruct_clip(model, *inputs, WINDOW, "cpu")
    # Remove brief high-frequency wrist and finger spikes. Smoothing the two
    # rotation rows avoids quaternion sign flips, then reproject onto SO(3).
    features = reconstructed[:, :, :2].flatten(2).numpy()
    filtered = gaussian_filter1d(features, sigma=2, axis=0)
    return rotation_6d_to_matrix(torch.from_numpy(filtered[pad:pad + frames]))


def pack_quaternions(matrices):
    values = Rotation.from_matrix(matrices.reshape(-1, 3, 3).numpy()).as_quat()
    return runtime_quaternions(values.reshape(*matrices.shape[:-2], 4))


def provenance(row, start):
    return {"recording_id": row["recording_id"], "start_frame": start, "start_seconds": start / FPS}


@torch.inference_mode()
def export():
    model, checkpoint, rows = read_model()
    parents = checkpoint["parents"]
    rests, candidates = [], []
    for row in rows:
        rest, clips = find_candidates(row, parents)
        rests.append(rest)
        candidates.extend(clips)
    _, rest_row, rest_frame = min(rests, key=lambda entry: entry[0])
    stance = reconstruct(model, rest_row, rest_frame, 1)[0]
    offsets = torch.from_numpy(np.load(Path(rest_row["cache_directory"]) / "offsets.npy"))
    candidates.sort(key=lambda entry: entry[0])
    count = 160
    if len(candidates) < count:
        raise ValueError("Insufficient qualifying training gestures")
    # Sample the full activity distribution, then rank the actual playback
    # trajectories after reconstruction and removal of root and leg movement.
    clips = []
    for index in np.linspace(0, .99 * (len(candidates) - 1), count).round().astype(int):
        _, row, start, envelope = candidates[index]
        rotations = reconstruct(model, row, start, FRAMES)
        rotations[:, FIXED] = stance[FIXED]
        positions = forward_kinematics(rotations[None], offsets, parents)[0]
        velocities = positions[:, WRISTS].diff(dim=0).norm(dim=-1) * FPS
        speed = velocities.mean().item()
        details = dict(provenance(row, start), wrist_speed_m_s=speed,
                       max_wrist_speed_m_s=velocities.max().item())
        clips.append((speed, details, envelope, pack_quaternions(rotations)))
    clips.sort(key=lambda entry: entry[0])

    report = {
        "format": "GSL2", "speaker_id": SPEAKER, "split": "beat_train",
        "checkpoint": str(CHECKPOINT.relative_to(PROJECT_ROOT)), "checkpoint_sha256": file_hash(CHECKPOINT),
        "train_index_sha256": checkpoint["train_index_sha256"], "epoch": checkpoint["epoch"] + 1,
        "fps": FPS, "frames_per_clip": FRAMES, "joints": JOINTS, "fixed_joint_indices": FIXED,
        "smoothing": "Gaussian on reconstructed 6D rotations, sigma 2 frames, then project to SO(3)",
        "rest": provenance(rest_row, rest_frame), "candidate_count": len(candidates), "count": count,
        "strength": "percentile rank of mean two-wrist speed after reconstruction on the rest rig",
        "audio": "20 paired 100 ms bins of mono RMS dBFS, floor -100 dBFS",
        "clips": [],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=REPORT.parent) as work:
        binary = Path(work) / OUTPUT.name
        with binary.open("wb") as handle:
            handle.write(struct.pack("<4siii", b"GSL2", count, FRAMES, JOINTS))
            handle.write(pack_quaternions(stance).tobytes())
            for index, (_, details, envelope, rotations) in enumerate(clips):
                strength = index / (count - 1)
                handle.write(struct.pack("<21f", strength, *envelope))
                handle.write(rotations.tobytes())
                report["clips"].append(dict(details, strength=strength))
        report["library_sha256"] = file_hash(binary)
        metadata = Path(work) / REPORT.name
        metadata.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        binary.replace(OUTPUT)
        metadata.replace(REPORT)
    print(f"Exported {count} gestures from {len(candidates)} candidates to {OUTPUT}")


if __name__ == "__main__":
    torch.set_num_threads(3)
    export()
