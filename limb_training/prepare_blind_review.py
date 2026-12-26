"""Prepare silent, anonymous BEAT validation clips for a motion-only review."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from limb_training.conditioned_data import VerifiedMotionDataset
from limb_training.config import PROJECT_ROOT, file_hash, read_config, resolve
from limb_training.geometry import forward_kinematics, rotation_6d_to_matrix
from limb_training.train_paired_sadness_probe import VALIDATION_REFERENCE_PROMPTS, reserve_references
from limb_training.train_recording_probe import scripted_rows
from limb_training.train_three_class import pilot_rows


SEED = 42118
PLAYBACK_FPS = 20
EXCERPT_SECONDS = 6
EXCERPT_CENTERS = (0.28, 0.72)
VIEW_ANGLES = (-18, 68)


def choose_stimuli(queries):
    random = np.random.default_rng(SEED)
    selected = [row for row in queries if row["emotion"] in ("happiness", "sadness")]
    for speaker in sorted({row["speaker_id"] for row in selected}, key=int):
        controls = sorted([row for row in queries if row["speaker_id"] == speaker and row["emotion"] == "neutral"],
                          key=lambda row: row["recording_id"])
        count = sum(row["speaker_id"] == speaker and row["emotion"] == "sadness" for row in selected)
        if len(controls) < count:
            raise ValueError("Insufficient same-performer neutral controls")
        selected.extend(controls[index] for index in random.choice(len(controls), count, replace=False))
    random.shuffle(selected)
    return selected


@torch.inference_mode()
def pose_excerpts(row, skeleton, fps):
    directory = Path(row["cache_directory"])
    features = np.load(directory / "rotations_6d.npy", mmap_mode="r", allow_pickle=False)
    translations = np.load(directory / "root_translation.npy", mmap_mode="r", allow_pickle=False)
    count = min(len(features), len(translations), row["cache_frames"], int(row["emotion_annotation_duration_seconds"] * fps))
    parents = [joint["parent"] for joint in skeleton["joints"]]
    offsets = torch.tensor([joint["offset"] for joint in skeleton["joints"]], dtype=torch.float32) * 0.01
    starts, sequences = [], []
    for fraction in EXCERPT_CENTERS:
        start = round(count * fraction - fps * EXCERPT_SECONDS / 2)
        frames = np.rint(start + np.arange(EXCERPT_SECONDS * PLAYBACK_FPS) * fps / PLAYBACK_FPS).astype(int)
        if start < 0 or frames[-1] >= count:
            raise ValueError(f"Short recording for review: {row['recording_id']}")
        rotations = rotation_6d_to_matrix(torch.from_numpy(features[frames]))
        root = torch.from_numpy(translations[frames])
        points = forward_kinematics(rotations.unsqueeze(0), offsets, parents, root.unsqueeze(0))[0].numpy()
        # Use the average pelvis heading to place cameras without removing within-excerpt turns.
        direction = rotations[:, 0, :, 2].mean(0).numpy()
        yaw = np.arctan2(direction[0], direction[2])
        points[:, :, 0] -= np.median(points[:, 0, 0])
        points[:, :, 1] -= np.percentile(points[:, :, 1], 2)
        points[:, :, 2] -= np.median(points[:, 0, 2])
        sequences.append((points, yaw))
        starts.append(start / fps)
    return sequences, starts


def line_styles(skeleton, parts):
    colors = {"torso": "#e8eef9", "left_arm": "#64d7fa", "right_arm": "#f2bd73",
              "left_leg": "#64d7fa", "right_leg": "#f2bd73"}
    code = {i: name for name, part in parts["parts"].items() for i in part["output_indices"]}
    return [(joint["parent"], index, colors[code[index]], 2 if "Hand" in joint["name"] and not joint["name"].endswith("Hand") else 4)
            for index, joint in enumerate(skeleton["joints"]) if joint["parent"] >= 0]


def panel(points, yaw, styles, side, radius=232):
    angle = yaw + np.deg2rad(VIEW_ANGLES[side])
    x = points[:, 0] * np.cos(angle) - points[:, 2] * np.sin(angle)
    z = points[:, 0] * np.sin(angle) + points[:, 2] * np.cos(angle)
    scale = radius / 2.60
    y = points[:, 1] * 0.992 - z * 0.126
    coords = np.column_stack((radius * 0.5 + x * scale, radius * 0.91 - y * scale))
    image = Image.new("RGB", (radius, radius), "#101a2b")
    draw = ImageDraw.Draw(image)
    draw.line((radius * 0.09, radius * 0.91, radius * 0.91, radius * 0.91), fill="#30425e", width=1)
    for parent, child, color, width in sorted(styles, key=lambda item: (z[item[0]] + z[item[1]]) / 2):
        draw.line([tuple(coords[parent]), tuple(coords[child])], fill=color, width=max(1, round(width * radius / 232)))
    return image


def make_stimulus(blind, identifier, poses, styles):
    frames = []
    sheet = Image.new("RGB", (1180, 590), "#0b1321")
    sheet_draw = ImageDraw.Draw(sheet)
    text_font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)
    sheet_draw.text((20, 9), f"{identifier}  |  time runs left to right  |  upper row front, lower row side", font=text_font)
    for excerpt, (points, yaw) in enumerate(poses):
        if excerpt == 1:
            separator = Image.new("RGB", (464, 232), "#101a2b")
            ImageDraw.Draw(separator).text((157, 104), "Second excerpt", font=text_font, fill="#d7e4fa")
            frames.extend([separator.copy() for _ in range(10)])
        for i, pose in enumerate(points):
            frame = Image.new("RGB", (464, 232), "#101a2b")
            for side in (0, 1):
                frame.paste(panel(pose, yaw, styles, side), (side * 232, 0))
            ImageDraw.Draw(frame).line((232, 20, 232, 212), fill="#30425e", width=1)
            frames.append(frame)
        row_top = 34 + excerpt * 277
        sheet_draw.text((20, row_top), f"Excerpt {excerpt + 1}", font=text_font)
        choose = np.rint(np.linspace(3, len(points) - 4, 9)).astype(int)
        for col, i in enumerate(choose):
            for side in (0, 1):
                sheet.paste(panel(points[i], yaw, styles, side, radius=123), (20 + col * 128, row_top + 24 + side * 124))
    name = f"clips/{identifier}"
    frames[0].save(blind / f"{name}.gif", save_all=True, append_images=frames[1:],
                   duration=1000 // PLAYBACK_FPS, loop=0, optimize=True)
    sheet.save(blind / f"{name}.png", optimize=True)
    return {"id": identifier, "gif": f"{name}.gif", "sheet": f"{name}.png"}


def indexed_predictions(relative, independent):
    sources = {"relative": relative["runs"]["relative"]["validation"]["reconstructed"],
               "independent": independent["validation"]["reconstructed"]}
    return {name: {row["recording_id"]: row["prediction"] for row in report["predictions"]}
            for name, report in sources.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path("manifests/emotion_audit"))
    parser.add_argument("--relative-report", type=Path, default=Path("runs/limb_paired_sadness_20261212/report.json"))
    parser.add_argument("--independent-report", type=Path, default=Path("runs/limb_paired_temporal_20261212/report.json"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty review directory")
    config = read_config()
    dataset = VerifiedMotionDataset(resolve(config, "cache_root"), "beat_validation", args.labels)
    queries, _, _ = reserve_references(pilot_rows(scripted_rows(dataset)), VALIDATION_REFERENCE_PROMPTS)
    chosen = choose_stimuli(queries)
    skeleton = json.loads(resolve(config, "skeleton").read_text(encoding="utf-8"))
    styles = line_styles(skeleton, json.loads(resolve(config, "body_parts").read_text(encoding="utf-8")))
    blind = args.output / "reviewer"
    private = args.output / "private"
    (blind / "clips").mkdir(parents=True)
    private.mkdir()
    stimuli, key = [], []
    for index, row in enumerate(chosen, start=1):
        identifier = f"M{index:02d}"
        poses, starts = pose_excerpts(row, skeleton, config["motion"]["target_fps"])
        stimuli.append(make_stimulus(blind, identifier, poses, styles))
        key.append({"id": identifier, "emotion": row["emotion"], "speaker_id": row["speaker_id"],
                    "recording_id": row["recording_id"], "excerpt_start_seconds": starts})
        print(f"Prepared {identifier} ({index}/{len(chosen)})", flush=True)
    manifest = {"stimuli": stimuli}
    (blind / "stimuli.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    relative = json.loads(args.relative_report.read_text(encoding="utf-8"))
    independent = json.loads(args.independent_report.read_text(encoding="utf-8"))
    fingerprints = (relative["annotated_index_sha256"]["validation"], independent["label_index_sha256"]["validation"])
    if any(value != dataset.label_index_sha256 for value in fingerprints):
        raise ValueError("Probe predictions use a different validation index")
    predictions = indexed_predictions(relative, independent)
    for row in key:
        row["predictions"] = {name: rows[row["recording_id"]] for name, rows in predictions.items()}
    protocol = {"split": "verified BEAT validation, paired-protocol queries; held-out test untouched",
                "selection": "all happiness and sadness queries; seeded neutral controls matched by performer count to sadness",
                "classes": dict(Counter(row["emotion"] for row in key)), "order_seed": SEED,
                "clip": "two fixed six-second excerpts at 28% and 72%; original motion on a common skeleton; no audio or face",
                "prediction_scope": "calibrated paired probes score full recording summaries on reconstructed motion",
                "annotated_validation_sha256": dataset.label_index_sha256,
                "probe_report_sha256": list(map(file_hash, (args.relative_report, args.independent_report)))}
    (private / "key.json").write_text(json.dumps({"protocol": protocol, "stimuli": key}, indent=2) + "\n", encoding="utf-8")
    template = PROJECT_ROOT / "limb_training/blind_review.html"
    if template.exists():
        html = template.read_text(encoding="utf-8")
        signature = "const stimuli = /* STIMULI */ [];"
        if html.count(signature) != 1:
            raise ValueError("Unexpected review template marker")
        (blind / "index.html").write_text(html.replace(signature, "const stimuli = " + json.dumps(stimuli) + ";"), encoding="utf-8")
    dataset.close()


if __name__ == "__main__":
    main()
