import argparse
import json
from pathlib import Path
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.io import wavfile
import torch
from limb_training.dataset import CachedMotionDataset, load_stats
from limb_training.models import LimbAutoencoder
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.config import file_hash
from preprocessing.skeleton import read_bvh_header


@torch.no_grad()
def reconstruct_clip(model, motion, root_velocity, window, device):
    """Blend overlapping predictions in 6D, then project back to rotations."""
    frames = len(motion)
    if frames < 1 or window < 2:
        raise ValueError("Clip and reconstruction window must be nonempty")
    if frames <= window:
        # Keep inference context at the training length, including short tails.
        padded_motion = torch.cat((motion, motion[-1:].expand(window - frames, -1, -1)))
        padded_root = torch.cat((root_velocity, root_velocity[-1:].expand(window - frames, -1)))
        prediction = model(padded_motion.unsqueeze(0).to(device), padded_root.unsqueeze(0).to(device))[0].cpu()
        return rotation_6d_to_matrix(prediction[:frames])
    stride = window // 2
    starts = list(range(0, frames - window + 1, stride))
    if starts[-1] != frames - window:
        starts.append(frames - window)
    weights = torch.hann_window(window + 2, periodic=False)[1:-1].reshape(window, 1, 1)
    blended = torch.zeros_like(motion)
    totals = torch.zeros(frames, 1, 1, dtype=motion.dtype)
    for start in starts:
        stop = start + window
        prediction = model(motion[start:stop].unsqueeze(0).to(device),
                           root_velocity[start:stop].unsqueeze(0).to(device))[0].cpu()
        blended[start:stop] += prediction * weights
        totals[start:stop] += weights
    if not torch.all(totals > 0):
        raise RuntimeError("Reconstruction left uncovered frames")
    matrices = rotation_6d_to_matrix(blended / totals)
    if not torch.isfinite(matrices).all():
        raise RuntimeError("Nonfinite reconstructed rotations")
    return matrices


def write_bvh(source_path, output, rotations, root_translation, fps, scale):
    header = read_bvh_header(source_path)
    joints = header["skeleton"]["joints"]
    hierarchy = []
    with open(source_path) as handle:
        for line in handle:
            if line.strip() == "MOTION":
                break
            hierarchy.append(line)
    values = np.zeros((len(rotations), header["skeleton"]["channel_count"]), dtype=np.float64)
    for index, joint in enumerate(joints):
        order = "".join(c[0] for c in joint["channels"] if c.endswith("rotation"))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
            euler = Rotation.from_matrix(rotations[:, index]).as_euler(order, degrees=True)
        rotation_index = 0
        for offset, channel in enumerate(joint["channels"]):
            target = joint["channel_start"] + offset
            if channel.endswith("position"):
                values[:, target] = root_translation[:, "XYZ".index(channel[0])] / scale
            else:
                values[:, target] = euler[:, rotation_index]
                rotation_index += 1
    with Path(output).open("w", encoding="utf-8") as handle:
        handle.writelines(hierarchy)
        handle.write(f"MOTION\nFrames: {len(rotations)}\nFrame Time: {1 / fps:.10f}\n")
        np.savetxt(handle, values, fmt="%.7f")


def main():
    parser = argparse.ArgumentParser(description="Export matching source/reconstruction BVH and WAV for Blender")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("beat_train", "beat_validation", "beat_test"), default="beat_validation")
    parser.add_argument("--window-index", type=int, default=0)
    parser.add_argument("--duration-seconds", type=float, help="Export a longer segment starting at the selected window, capped at recording end")
    parser.add_argument("--output", type=Path, default=Path("runs/blender_comparison"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.duration_seconds is not None and (not np.isfinite(args.duration_seconds) or args.duration_seconds <= 0):
        parser.error("duration seconds must be finite and positive")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    root = Path(checkpoint["cache_root"])
    if file_hash(root / "train_stats.npz") != checkpoint["stats_sha256"] or file_hash(root / "beat_train.jsonl") != checkpoint["train_index_sha256"]:
        raise ValueError("Export cache/statistics differ from the checkpoint")
    dataset = CachedMotionDataset(root, args.split, config["motion"]["window_frames"], config["motion"]["stride_frames"], allow_partial=checkpoint["smoke_run"])
    item = dataset[args.window_index]
    row = dataset.rows[item["recording"]]
    metadata = json.loads((Path(row["cache_directory"]) / "metadata.json").read_text())
    fps, scale = metadata["fps"], metadata["recipe"]["source_units_to_metres"]
    if args.duration_seconds is not None:
        start = item["start_frame"]
        stop = min(row["cache_frames"], start + max(1, round(args.duration_seconds * fps)))
        for key, filename in (("motion", "rotations_6d"), ("root_velocity", "root_velocity"),
                              ("root_translation", "root_translation")):
            values = np.load(Path(row["cache_directory"]) / (filename + ".npy"), mmap_mode="r")
            item[key] = torch.from_numpy(values[start:stop].copy())
            values._mmap.close()
    model = LimbAutoencoder(checkpoint["body_parts"], load_stats(root), config["training"]["limb_channels"])
    model.load_state_dict(checkpoint["model"])
    model.to(args.device).eval()
    with torch.no_grad():
        predicted = reconstruct_clip(model, item["motion"], item["root_velocity"],
                                     config["motion"]["window_frames"], args.device).numpy()
        target = rotation_6d_to_matrix(item["motion"]).numpy()
    args.output.mkdir(parents=True, exist_ok=True)
    fps, scale = metadata["fps"], metadata["recipe"]["source_units_to_metres"]
    for name, rotations in (("ground_truth", target), ("reconstruction", predicted)):
        write_bvh(row["motion_path"], args.output / (name + ".bvh"), rotations, item["root_translation"].numpy(), fps, scale)
    try:
        sample_rate, audio = wavfile.read(row["audio_path"], mmap=True)
    except ValueError:
        # Packed 24-bit PCM cannot be memory mapped by scipy.io.wavfile.
        sample_rate, audio = wavfile.read(row["audio_path"], mmap=False)
    start_sample = int(item["start_frame"] / fps * sample_rate)
    samples = int(len(predicted) / fps * sample_rate)
    segment = np.array(audio[start_sample:start_sample + samples], copy=True)
    if len(segment) != samples:
        raise ValueError("Corresponding audio segment is too short")
    wavfile.write(args.output / "audio.wav", sample_rate, segment)
    report = {"checkpoint": str(args.checkpoint.resolve()), "smoke_run": checkpoint["smoke_run"],
              "source_bvh": row["motion_path"], "source_audio": row["audio_path"],
              "target_start_frame": item["start_frame"], "target_start_seconds": item["start_frame"] / fps,
              "frames": len(predicted), "fps": fps, "duration_seconds": len(predicted) / fps,
              "requested_duration_seconds": args.duration_seconds,
              "reconstruction_window_frames": config["motion"]["window_frames"],
              "stitching": "50-percent overlap; Hann-weighted 6D prediction blending, projected to SO(3)",
              "bvh_scale_for_blender": scale,
              "phase": "limb_reconstruction", "emotion_conditioning": False,
              "root_translation": "copied from corresponding input window",
              "files": {name: str((args.output / name).resolve()) for name in ("ground_truth.bvh", "reconstruction.bvh", "audio.wav")}}
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    dataset.close()


if __name__ == "__main__":
    main()
