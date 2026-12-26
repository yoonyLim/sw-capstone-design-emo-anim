"""Export a held-out BEAT recording with two fitted body-style controls."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.io import wavfile

from limb_training.conditioned_data import VerifiedMotionDataset
from limb_training.config import file_hash
from limb_training.export_conditioned import read_clip
from limb_training.export_reconstruction import reconstruct_clip, write_bvh
from limb_training.geometry import angular_error_degrees, rotation_6d_to_matrix
from limb_training.style_controls import STYLES, load_style
from limb_training.train_paired_sadness_probe import VALIDATION_REFERENCE_PROMPTS, reserve_references
from limb_training.train_recording_probe import scripted_rows
from limb_training.train_three_class import pilot_rows
from preprocessing.audio import read_wav_header
from preprocessing.motion import read_motion
from preprocessing.skeleton import read_bvh_header


def available_frames(row, fps):
    return min(row["cache_frames"], math.floor(row["audio_seconds"] * fps),
               math.floor(row["emotion_annotation_duration_seconds"] * fps))


def choose_source(queries, frame_count, fps, recording_id=None):
    for row in queries:
        if row["emotion"] == "neutral" and available_frames(row, fps) >= frame_count and (
                recording_id is None or row["recording_id"] == recording_id):
            return row
    raise ValueError("Select a longer, neutral, non-reference BEAT validation recording")


def rotation_changes(styled, baseline, parts):
    angle = angular_error_degrees(styled, baseline)
    angle = torch.where((styled == baseline).all(dim=(-1, -2)), 0.0, angle)
    return {name: round(angle[:, part["output_indices"]].mean().item(), 5) for name, part in parts.items()}


def verify_export(staging, names, source, frames, fps, sample_rate, samples, translation, scale):
    topology = read_bvh_header(source)["skeleton"]["topology_signature"]
    for name in names:
        header, motion = read_motion(staging / name)
        if (header["frames"] != frames or abs(header["fps"] - fps) > 1e-5
                or header["skeleton"]["topology_signature"] != topology):
            raise ValueError(f"Written BVH does not match the agreed timeline or skeleton: {name}")
        root = header["skeleton"]["joints"][0]
        channels = [root["channel_start"] + root["channels"].index(axis + "position") for axis in "XYZ"]
        if not np.allclose(motion[:, channels] * scale, translation, rtol=0, atol=1e-6):
            raise ValueError(f"Root path changed during export: {name}")
    audio = read_wav_header(staging / "audio.wav")
    if audio["sample_rate"] != sample_rate or audio["samples"] != samples:
        raise ValueError("Written audio does not match the cropped source")


@torch.inference_mode()
def export(args):
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Select a new export directory: {output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or the CUDA training environment.")
    torch.set_num_threads(4)
    model = load_style(args.checkpoint, device)
    if not model.profile.get("quality_passed"):
        raise ValueError("No verified style-control checkpoint to export")
    settings = model.base_checkpoint["config"]["motion"]
    window, fps = settings["window_frames"], settings["target_fps"]
    frames = round(args.duration_seconds * fps)
    if frames < 2:
        raise ValueError("The comparison needs at least two frames")
    split = "beat_validation"
    label_root = args.labels or Path(model.profile["label_root"])
    dataset = VerifiedMotionDataset(model.base_checkpoint["cache_root"], split, label_root, window, settings["stride_frames"])
    try:
        validation_sha = dataset.label_index_sha256
        if validation_sha != model.profile["label_sha256"]["validation"]:
            raise ValueError("The validation labels differ from the style checkpoint")
        queries, _, _ = reserve_references(pilot_rows(scripted_rows(dataset)), VALIDATION_REFERENCE_PROMPTS)
        row = choose_source(queries, frames, fps, args.recording_id)
    finally:
        dataset.close()
    # The midpoint is fixed by the recording length, independent of the control outputs.
    start = (available_frames(row, fps) - frames) // 2
    motion, velocity, translation, sample_rate, audio, scale = read_clip(row, start, frames, fps)
    source = rotation_6d_to_matrix(motion)
    baseline = reconstruct_clip(model.baseline, motion, velocity, window, device)
    base_6d = baseline[..., :2, :].reshape(1, frames, motion.shape[1], 6).to(device)
    if args.part and not set(args.part) <= set(model.baseline.parts):
        raise ValueError(f"Unknown body part. Choose from {', '.join(model.baseline.parts)}.")
    strengths = {part: float(not args.part or part in args.part) for part in model.baseline.parts}
    weights = torch.tensor(list(strengths.values()), device=device) if args.part else None
    motions = {"ground_truth.bvh": source, "reconstruction.bvh": baseline}
    variants = {}
    for title, label in STYLES.items():
        output_values = model.apply(base_6d, title, strength=args.strength, part_strengths=weights)
        if output_values.shape != base_6d.shape or not torch.isfinite(output_values).all():
            raise ValueError(f"{title} control returned invalid motion")
        unchanged = (output_values == base_6d).all(dim=-1)[0, ..., None, None].cpu()
        matrices = torch.where(unchanged, baseline, rotation_6d_to_matrix(output_values[0]).cpu())
        filename = f"style_{title}.bvh"
        motions[filename] = matrices
        variants[title] = {"file": filename, "fitting_label": label,
                           "mean_local_rotation_change_degrees": rotation_changes(matrices, baseline, model.baseline.parts)}
    if not all(torch.isfinite(rotations).all().item() for rotations in motions.values()):
        raise ValueError("The comparison contains nonfinite rotations")

    report = {"phase": "empirical_body_style_control", "smoke_run": False, "split": split,
              "interpretation": "Expansive and subdued body style controls estimated from observed motion; no emotion recognition result.",
              "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": file_hash(args.checkpoint),
              "baseline_sha256": model.profile["baseline_sha256"],
              "baseline_stats_sha256": model.base_checkpoint["stats_sha256"],
              "label_index_sha256": validation_sha, "recording_id": row["recording_id"], "speaker_id": row["speaker_id"],
              "source_bvh": row["motion_path"], "source_audio": row["audio_path"], "source_emotion": row["emotion"],
              "emotion_annotation_sha256": row["emotion_annotation_sha256"], "taxonomy": list(model.taxonomy),
              "target_emotions": variants, "strength": args.strength, "part_strengths": strengths,
              "target_start_frame": start, "target_start_seconds": start / fps, "frames": frames, "fps": fps,
              "duration_seconds": frames / fps, "requested_duration_seconds": args.duration_seconds,
              "bvh_scale_for_blender": scale, "reconstruction_window_frames": window,
              "stitching": "Hann-weighted Stage 1 predictions at 50-percent overlap, then one style pass over the complete segment",
              "root_translation": "copied from the source clip for every rig", "audio": "one original source track shared by every rig",
              "files": {name: str(output / name) for name in (*motions, "audio.wav")}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".style_export_", dir=output.parent) as working:
        staging = Path(working) / "comparison"
        staging.mkdir()
        for name, rotations in motions.items():
            write_bvh(row["motion_path"], staging / name, rotations.numpy(), translation.numpy(), fps, scale)
        wavfile.write(staging / "audio.wav", sample_rate, audio)
        verify_export(staging, motions, row["motion_path"], frames, fps, sample_rate, len(audio), translation.numpy(), scale)
        (staging / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Optional relocation of the verified labels")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--duration-seconds", type=float, default=20)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--recording-id", help="An optional neutral, non-reference BEAT validation recording")
    parser.add_argument("--part", action="append", help="Scope the style to one part. Repeat to select multiple parts.")
    args = parser.parse_args()
    if not math.isfinite(args.duration_seconds) or args.duration_seconds <= 0:
        parser.error("Duration must be finite and positive")
    if not math.isfinite(args.strength) or not 0 <= args.strength <= 1:
        parser.error("Strength must be between zero and one")
    print(json.dumps(export(args), indent=2))


if __name__ == "__main__":
    main()
