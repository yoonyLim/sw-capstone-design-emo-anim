"""Score direct speech-to-gesture predictions on a fixed, root-relative BEAT rig."""

from collections import defaultdict
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from limb_training.config import PROJECT_ROOT
from limb_training.geometry import angular_error_degrees, forward_kinematics, rotation_6d_to_matrix
from limb_training.speech_features import FPS
from limb_training.speech_pairs import JOINTS


SMOOTH_SECONDS = 0.3
ACTIVE_SPEED = 0.05
MIN_VARIATION = 1e-5


def _rig():
    joints = json.loads((PROJECT_ROOT / "assets/skeletons/beat_skeleton.json").read_text())["joints"]
    indices = [0, *JOINTS]
    parents = [-1] + [indices.index(joints[i]["parent"]) for i in JOINTS]
    offsets = torch.tensor([joints[i]["offset"] for i in indices], dtype=torch.float64) * 0.01
    wrists = [i for i, index in enumerate(indices) if joints[index]["name"] in ("LeftHand", "RightHand")]
    return parents, offsets, wrists


def _positions(rotations, parents, offsets, wrists):
    root = torch.eye(3, dtype=rotations.dtype).expand(len(rotations), 1, 3, 3)
    full = torch.cat((root, rotations), dim=1)
    return forward_kinematics(full[None], offsets, parents)[0, :, wrists]


@torch.inference_mode()
def _frame_metrics(pred, target, reference):
    # Process blocks independently, then take differences only within recordings.
    # This bounds temporary matrix and FK memory for the entire 15 Hz split.
    rig = _rig()
    baseline = rotation_6d_to_matrix(torch.tensor(reference, dtype=torch.float64)[None])
    baseline_wrists = _positions(baseline, *rig)
    errors = np.empty((len(pred), 4), dtype=np.float64)
    wrists = np.empty((len(pred), 2, 2, 3), dtype=np.float64)
    for start in range(0, len(pred), 8192):
        block = slice(start, start + 8192)
        generated = rotation_6d_to_matrix(torch.tensor(pred[block], dtype=torch.float64))
        actual = rotation_6d_to_matrix(torch.tensor(target[block], dtype=torch.float64))
        predicted_wrists = _positions(generated, *rig)
        actual_wrists = _positions(actual, *rig)
        wrists[block, 0] = predicted_wrists.numpy()
        wrists[block, 1] = actual_wrists.numpy()
        errors[block, 0] = angular_error_degrees(generated, actual).mean(1).numpy()
        errors[block, 1] = angular_error_degrees(baseline, actual).mean(1).numpy()
        errors[block, 2] = (predicted_wrists - actual_wrists).norm(dim=-1).mean(1).numpy() * 1000
        errors[block, 3] = (baseline_wrists - actual_wrists).norm(dim=-1).mean(1).numpy() * 1000
    return errors, wrists


def _activity(wrists):
    # Average the speed magnitudes to avoid cancellation of opposing arm movements.
    speeds = np.linalg.norm(np.diff(wrists, axis=0), axis=-1).mean(axis=2) * FPS
    means = speeds.mean(axis=0)
    active = (speeds > ACTIVE_SPEED).mean(axis=0)
    aligned = shifted = gain = None
    if len(speeds) >= 4:
        trace = gaussian_filter1d(speeds, sigma=SMOOTH_SECONDS * FPS, axis=0)
        trace -= trace.mean(axis=0)
        std = trace.std(axis=0)
        if std.min() > MIN_VARIATION:
            generated, actual = (trace / std).T
            aligned = float(np.clip(np.mean(generated * actual), -1, 1))
            shifted = float(np.mean([np.mean(np.roll(generated, len(generated) * k // 4) * actual)
                                     for k in (1, 2, 3)]))
            gain = aligned - shifted
    return {
        "speed_m_s": float(means[0]), "true_speed_m_s": float(means[1]),
        "speed_ratio": float(means[0] / means[1]) if means[1] > MIN_VARIATION else None,
        "active_fraction": float(active[0]), "true_active_fraction": float(active[1]),
        "timing_corr": aligned, "shifted_corr": shifted, "timing_gain": gain,
    }


def _summarize(rows):
    summary = {"recordings": len(rows),
               "valid_timing": sum(row["timing_gain"] is not None for row in rows),
               "timing_wins": sum(row["timing_gain"] is not None and row["timing_gain"] > 0 for row in rows)}
    for key in rows[0]:
        if key in ("recording_id", "speaker_id", "frames"):
            continue
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = float(np.median(values)) if values else None
    return summary


def evaluate(pred, target, reference, lengths, speakers, recordings):
    """Evaluate concatenated [T,16,6] predictions against recorded and mean poses."""
    lengths = np.asarray(lengths)
    if (lengths.ndim != 1 or not len(lengths) or lengths.dtype.kind not in "iu" or lengths.min() < 2
            or len(lengths) != len(speakers) or len(lengths) != len(recordings)):
        raise ValueError("Expected one speaker and recording ID per sequence of at least two frames")
    if (pred.shape != target.shape or pred.shape != (int(lengths.sum()), len(JOINTS), 6)
            or reference.shape != pred.shape[1:] or not all(np.isfinite(x).all() for x in (pred, target, reference))):
        raise ValueError("Expected finite paired 6D rotations and a single training reference pose")
    errors, wrists = _frame_metrics(pred, target, reference)
    rows = []
    grouped = defaultdict(list)
    start = 0
    for frames, speaker, recording in zip(lengths, speakers, recordings):
        stop = start + int(frames)
        angle, baseline_angle, position, baseline_position = errors[start:stop].mean(axis=0).tolist()
        row = {"recording_id": str(recording), "speaker_id": str(speaker), "frames": int(frames),
               "angle_deg": angle, "baseline_angle_deg": baseline_angle,
               "wrist_error_mm": position, "baseline_wrist_error_mm": baseline_position,
               **_activity(wrists[start:stop])}
        rows.append(row)
        grouped[str(speaker)].append(row)
        start = stop
    return {
        "summary": _summarize(rows),
        "by_speaker": {speaker: _summarize(items) for speaker, items in grouped.items()},
        "per_recording": rows,
        "protocol": {
            "fps": FPS, "joint_indices": JOINTS,
            "rig": "Canonical BEAT offsets in metres, identity root, no translation.",
            "pose": "Mean local angular error over 16 joints and mean Euclidean wrist error over both hands. "
                    "Baseline repeats the training-mean 6D pose projected to rotations.",
            "activity": f"Mean speed of the two wrists per step. Active above {ACTIVE_SPEED} m/s. "
                        "Speed ratio divides mean generated speed by mean recorded speed.",
            "timing": f"Within-recording Pearson correlation of speeds smoothed with Gaussian sigma {SMOOTH_SECONDS}s. "
                      "Shifted control averages correlations after rolling the generated speed trace by one, two "
                      "and three quarters of its length. Timing gain is aligned minus shifted per recording.",
            "aggregate": "Median over recordings, omitting undefined values. Wins count positive timing gains. "
                         "Timing requires at least four speed samples and both standard deviations above 1e-5 m/s.",
        },
    }
