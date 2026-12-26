"""Export one held-out BEAT clip with reconstruction and two target emotions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
import torch

from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.conditioned import ConditionedMotion, load_baseline
from limb_training.conditioned_data import EMOTIONS, VerifiedMotionDataset, scripted_indices
from limb_training.export_reconstruction import reconstruct_clip, write_bvh
from limb_training.geometry import angular_error_degrees, rotation_6d_to_matrix
from limb_training.recording_features import MotionFeatures
from limb_training.train_recording_probe import reconstruct_clips


def choose_window(dataset, fps, duration, window_index, recording_id, source_emotion, targets, scripted_only=False,
                  taxonomy=EMOTIONS, calibration_recordings=None):
    """Choose the first verified window with enough paired coverage, if possible."""
    if window_index is not None:
        candidates = [window_index]
    else:
        # Later windows in the same recording cannot provide a longer clip.
        candidates = [start for start, end in zip([0, *dataset.ends[:-1]], dataset.ends) if start < end]

    scripted = set(scripted_indices(dataset).tolist()) if scripted_only else None
    fallback = None
    for index in candidates:
        if scripted is not None and index not in scripted:
            continue
        recording, start = dataset.locate(index)
        row = dataset.rows[recording]
        if recording_id is not None and row["recording_id"] != recording_id:
            continue
        if calibration_recordings is not None:
            references = calibration_recordings.get(row["speaker_id"])
            if not references or row["recording_id"] in references:
                if recording_id is not None or window_index is not None:
                    raise ValueError("Select a non-reference query from a speaker with neutral calibration")
                continue
        emotion = EMOTIONS[int(dataset.labels[index])]
        if emotion not in taxonomy or emotion in targets or (source_emotion is not None and emotion != source_emotion):
            continue
        available = min(row["cache_frames"], int(row["audio_seconds"] * fps),
                        int(row["emotion_annotation_duration_seconds"] * fps)) - start
        if available <= 0:
            continue
        if available >= round(duration * fps):
            return row, start, available, emotion
        if fallback is None or available > fallback[2]:
            fallback = row, start, available, emotion
    if fallback is None:
        raise ValueError("No verified source window matches the checkpoint classes and requested emotions")
    return fallback


def read_clip(row, start, frame_count, fps):
    cache = Path(row["cache_directory"])
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    if metadata["fps"] != fps:
        raise ValueError("Cached clip FPS differs from the baseline configuration")
    arrays = []
    for name in ("rotations_6d", "root_velocity", "root_translation"):
        values = np.load(cache / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        arrays.append(torch.from_numpy(values[start:start + frame_count].copy()))
        values._mmap.close()
    try:
        sample_rate, audio = wavfile.read(row["audio_path"], mmap=True)
    except ValueError:
        sample_rate, audio = wavfile.read(row["audio_path"], mmap=False)
    first_sample = round(start * sample_rate / fps)
    stop_sample = round((start + frame_count) * sample_rate / fps)
    segment = np.array(audio[first_sample:stop_sample], copy=True)
    if any(len(array) != frame_count for array in arrays) or len(segment) != stop_sample - first_sample:
        raise ValueError("Motion or audio is shorter than the paired cache metadata")
    return *arrays, sample_rate, segment, metadata["recipe"]["source_units_to_metres"]


def read_calibration_config(checkpoint):
    if not checkpoint.get("neutral_reference_required", False):
        return None
    mean, scale = (checkpoint[name] for name in ("neutral_ref_feature_mean", "neutral_ref_feature_scale"))
    if (not isinstance(mean, torch.Tensor) or not isinstance(scale, torch.Tensor) or mean.ndim != 1
            or not mean.numel() or scale.shape != mean.shape or not torch.isfinite(mean).all()
            or not torch.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Checkpoint has invalid neutral reference normalization statistics")
    references = checkpoint["reference_recordings_by_speaker"]
    if not isinstance(references, dict) or not references:
        raise ValueError("Checkpoint requires verified neutral reference recordings")
    for speaker, recordings in references.items():
        if (not isinstance(speaker, str) or not isinstance(recordings, (list, tuple))
                or len(recordings) != 2 or any(not isinstance(item, str) or not item.startswith(f"{speaker}/")
                                               for item in recordings) or len(set(recordings)) != 2):
            raise ValueError(f"Expected two distinct neutral reference IDs for speaker {speaker}")
    return mean, scale, references


@torch.no_grad()
def extract_export_reference(dataset, source, calibration, baseline, frozen, device, checkpoint):
    from limb_training.train_paired_adapters import extract_reference

    mean, scale, references = calibration
    identifiers = references[source["speaker_id"]]
    by_id = {row["recording_id"]: row for row in dataset.rows}
    rows = []
    for key in identifiers:
        row = by_id.get(key)
        if (row is None or row["speaker_id"] != source["speaker_id"] or row["emotion_id"] != EMOTIONS.index("neutral")
                or key == source["recording_id"]):
            raise ValueError(f"Neutral reference is not a distinct verified take from the source speaker: {key}")
        rows.append(row)
    config = frozen["config"]
    skeleton = json.loads((PROJECT_ROOT / config["skeleton"]).read_text(encoding="utf-8"))
    args = argparse.Namespace(frames=checkpoint.get("neutral_ref_frames", 128),
                              clips=checkpoint.get("neutral_ref_clips", 12),
                              baseline_window=config["motion"]["window_frames"], fps=config["motion"]["target_fps"])
    if type(args.frames) is not int or type(args.clips) is not int or args.frames < args.baseline_window or (
            args.frames % args.baseline_window) or args.clips < 1:
        raise ValueError("Checkpoint has invalid neutral reference motion window settings")
    extractor = MotionFeatures(skeleton, args.fps).to(device)
    values = extract_reference(rows, baseline, extractor, args, device)
    if values.shape != mean.shape or not torch.isfinite(values).all():
        raise ValueError("Neutral reference features do not match the checkpoint")
    normalized = ((values.to(device) - mean.to(device)) / scale.to(device)).clamp(-5, 5)
    return normalized, rows


@torch.no_grad()
def predict_target(model, reconstruct, motion, velocity, window, device, source, target, strengths, neutral_reference=None):
    def forward(inputs, root_velocity):
        source_ids = torch.full((len(inputs),), source, device=inputs.device, dtype=torch.long)
        target_ids = torch.full_like(source_ids, target)
        baseline = reconstruct(inputs, root_velocity)
        if neutral_reference is None:
            return model.apply_to_baseline(baseline, source_ids, target_ids, strengths)
        return model.apply_to_baseline(baseline, source_ids, target_ids, strengths,
                                       neutral_reference=neutral_reference.expand(len(inputs), -1))

    return reconstruct_clip(forward, motion, velocity, window, device)


def export(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu or activate the CUDA training environment")
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Select a new export directory: {output}")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    taxonomy = tuple(checkpoint["taxonomy"])
    if len(taxonomy) < 3 or len(set(taxonomy)) != len(taxonomy) or not set(taxonomy) <= set(EMOTIONS):
        raise ValueError("Checkpoint must declare at least three distinct verified BEAT emotions")
    classes = checkpoint.get("classes", len(taxonomy))
    if type(classes) is not int or classes != len(taxonomy):
        raise ValueError("Checkpoint class count differs from its emotion taxonomy")
    if args.source_emotion is not None and args.source_emotion not in taxonomy:
        raise ValueError(f"Source emotion is unavailable in this checkpoint; choose from {', '.join(taxonomy)}")
    targets = args.targets
    if targets is None:
        if taxonomy == tuple(EMOTIONS):
            targets = ("happiness", "anger")
        else:
            default_source = args.source_emotion or ("neutral" if "neutral" in taxonomy else taxonomy[0])
            targets = tuple(emotion for emotion in taxonomy if emotion != default_source)[:2]
    if len(targets) != 2 or len(set(targets)) != 2 or not set(targets) <= set(taxonomy):
        raise ValueError(f"Select two distinct target emotions from {', '.join(taxonomy)}")
    if args.source_emotion in targets:
        raise ValueError("Source emotion must differ from both target emotions")
    calibration = read_calibration_config(checkpoint)
    split = args.split or ("beat_test" if calibration is None and taxonomy == tuple(EMOTIONS) else "beat_validation")
    if calibration is not None and split != "beat_validation":
        raise ValueError("Calibrated comparisons use verified neutral references from the BEAT validation split")
    baseline_path = args.baseline or Path(checkpoint["baseline_path"])
    if file_hash(baseline_path) != checkpoint["baseline_sha256"]:
        raise ValueError("Baseline checkpoint differs from the recorded adapter checkpoint dependency")
    baseline, frozen = load_baseline(baseline_path, device)
    baseline.eval()
    model_options = {"reference_channels": calibration[0].numel()} if calibration is not None else {}
    model = ConditionedMotion(baseline, classes=classes, limit=checkpoint.get("limit", 0.15), **model_options).to(device).eval()
    model.adapters.load_state_dict(checkpoint["adapters"])
    parts = tuple(baseline.parts)
    if args.part and not set(args.part) <= set(parts):
        raise ValueError(f"Unknown body part; choose from {', '.join(parts)}")
    strengths = torch.tensor([1.0 if not args.part or part in args.part else 0.0 for part in parts], device=device)
    settings = frozen["config"]["motion"]
    model.baseline_window = settings["window_frames"]
    context = checkpoint.get("context_windows", 1)
    if type(context) is not int or context < 1:
        raise ValueError("Checkpoint context_windows must be a positive integer")
    window, stride, fps = (model.baseline_window * context, settings["stride_frames"] * context,
                           settings["target_fps"])
    reconstruction = checkpoint.get("baseline_reconstruction", "nonoverlapping")
    if reconstruction == "hann_overlap":
        def reconstruct(inputs, root_velocity):
            return reconstruct_clips(model.baseline, inputs, root_velocity, model.baseline_window)
    elif reconstruction == "nonoverlapping":
        reconstruct = model.reconstruct
    else:
        raise ValueError(f"Unsupported baseline reconstruction method: {reconstruction}")
    dataset = VerifiedMotionDataset(frozen["cache_root"], split, checkpoint["label_root"], window, stride)
    source_filter = args.source_emotion
    if not any((args.window_index is not None, args.recording_id, source_filter)):
        source_filter = "neutral" if "neutral" not in targets else None
    neutral_reference, reference_rows = None, []
    try:
        expected = checkpoint.get("label_sha256", {}).get("validation")
        if calibration is not None and expected and expected != dataset.label_index_sha256:
            raise ValueError("Verified validation labels differ from the calibrated checkpoint")
        row, start, available, source = choose_window(dataset, fps, args.duration_seconds, args.window_index,
                                                       args.recording_id, source_filter, targets,
                                                       scripted_only=checkpoint.get("scripted_only", False),
                                                       taxonomy=taxonomy,
                                                       calibration_recordings=calibration[2] if calibration is not None else None)
        if calibration is not None:
            neutral_reference, reference_rows = extract_export_reference(dataset, row, calibration, baseline,
                                                                         frozen, device, checkpoint)
    finally:
        dataset.close()
    frame_count = min(available, max(1, round(args.duration_seconds * fps)))
    motion, velocity, translation, sample_rate, audio, scale = read_clip(row, start, frame_count, fps)
    reference = rotation_6d_to_matrix(motion)
    reconstructed = reconstruct_clip(reconstruct, motion, velocity, window, device)
    motions = {"ground_truth.bvh": reference, "reconstruction.bvh": reconstructed}
    variations = {}
    for target in targets:
        filename = f"target_{target}.bvh"
        treatment = predict_target(model, reconstruct, motion, velocity, window, device, taxonomy.index(source),
                                   taxonomy.index(target), strengths, neutral_reference=neutral_reference)
        motions[filename] = treatment
        change = angular_error_degrees(treatment, reconstructed)
        change[(treatment == reconstructed).all(dim=(-1, -2))] = 0
        variations[target] = {"file": filename, "mean_local_rotation_change_degrees": {
            part: change[:, config["output_indices"]].mean().item() for part, config in baseline.parts.items()}}

    if not all(torch.isfinite(rotations).all().item() for rotations in motions.values()):
        raise RuntimeError("An exported motion contains nonfinite rotations")
    report = {
        "phase": "limb_emotion_conditioning", "smoke_run": bool(checkpoint.get("smoke_run", False)),
        "checkpoint": str(args.checkpoint.resolve()), "baseline_checkpoint": str(baseline_path.resolve()),
        "baseline_sha256": checkpoint["baseline_sha256"], "split": split,
        "label_index_sha256": dataset.label_index_sha256, "recording_id": row["recording_id"],
        "speaker_id": row["speaker_id"], "source_bvh": row["motion_path"], "source_audio": row["audio_path"],
        "source_emotion": source, "emotion_annotation_sha256": row["emotion_annotation_sha256"],
        "taxonomy": taxonomy,
        "target_emotions": variations, "part_strengths": dict(zip(parts, strengths.tolist())),
        "target_start_frame": start, "target_start_seconds": start / fps, "frames": frame_count,
        "fps": fps, "duration_seconds": frame_count / fps, "requested_duration_seconds": args.duration_seconds,
        "reconstruction_window_frames": model.baseline_window, "adapter_window_frames": window,
        "baseline_reconstruction": reconstruction,
        "bvh_scale_for_blender": scale,
        "stitching": "50-percent overlap with Hann-weighted 6D predictions projected to SO(3)",
        "root_translation": "copied from the source clip for all variants",
        "audio": "original audio shared by all variants; target emotions are supplied manually",
        "files": {name: str(output / name) for name in (*motions, "audio.wav")},
    }
    if calibration is not None:
        report["neutral_reference_recordings"] = [{"recording_id": item["recording_id"],
                                                  "emotion_annotation_sha256": item["emotion_annotation_sha256"]}
                                                 for item in reference_rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".emotion_export_", dir=output.parent) as working:
        staging = Path(working) / "comparison"
        staging.mkdir()
        for name, rotations in motions.items():
            write_bvh(row["motion_path"], staging / name, rotations.numpy(), translation.numpy(), fps, scale)
        wavfile.write(staging / "audio.wav", sample_rate, audio)
        (staging / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Relocate the original baseline checkpoint without changing its hash")
    parser.add_argument("--output", type=Path, required=True, help="A new comparison directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--split", choices=("beat_validation", "beat_test"),
                        help="Defaults to validation for pilot/calibrated checkpoints and test for legacy eight-class models")
    parser.add_argument("--duration-seconds", type=float, default=10.0)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--window-index", type=int, help="Window index in the verified split")
    selection.add_argument("--recording-id", help="Use the first verified window of this recording")
    parser.add_argument("--source-emotion", choices=EMOTIONS)
    parser.add_argument("--targets", choices=EMOTIONS, nargs=2, metavar=("TARGET1", "TARGET2"),
                        help="Two target emotions from the checkpoint; defaults to happiness and sadness for the pilot")
    parser.add_argument("--part", action="append", help="Part allowed to change; repeat to select several")
    args = parser.parse_args()
    if not np.isfinite(args.duration_seconds) or args.duration_seconds <= 0:
        parser.error("Duration must be finite and positive")
    if args.targets and len(set(args.targets)) != 2:
        parser.error("Select two distinct target emotions")
    print(json.dumps(export(args), indent=2))


if __name__ == "__main__":
    main()
