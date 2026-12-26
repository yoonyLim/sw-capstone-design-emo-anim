"""Compare captured, separated and five-part motion on the complete source WAV.

python -m limb_training.preview_limb_specific input.npz output.mp4
Input arrays recorded, separated and limb are [frames, 16, 6] at 15 Hz.
Scalar strings wav and recording_id identify the audited test recording.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
import torch

from limb_training.config import PROJECT_ROOT, read_jsonl
from limb_training.preview_separated import BACKGROUND
from limb_training.preview_speech_models import (
    AA, body, find_ffmpeg, font, label, line, project, skeleton,
)
from limb_training.speech_metrics import SMOOTH_SECONDS, _rig
from limb_training.speech_pairs import FPS, JOINTS


WIDTH, HEIGHT = 1440, 810
CENTERS = (252, 720, 1188)
COLORS = ("#DFEAF7", "#61DFC1", "#FFAC69")
NAMES = ("Recorded", "Separated", "Five-part")
X0, X1 = 215, WIDTH - 46
Y0 = (526, 666)
CHART_H = 100
PANEL_TOP, PANEL_H = 141, 334


def wrist_speeds(xyz):
    # The BEAT rig lists RightHand before LeftHand. Read anatomical side
    # from the joint names, independent of the camera's orientation.
    joints = json.loads((PROJECT_ROOT / "assets/skeletons/beat_skeleton.json").read_text())["joints"]
    by_name = {joints[JOINTS[i - 1]]["name"]: i for i in _rig()[-1]}
    hands = [by_name["LeftHand"], by_name["RightHand"]]
    change = np.diff(xyz[:, :, hands], axis=1)
    speeds = np.linalg.norm(change, axis=-1) * FPS
    return gaussian_filter1d(speeds, sigma=SMOOTH_SECONDS * FPS, axis=1)


@torch.inference_mode()
def prepare(path):
    with np.load(path, allow_pickle=False) as source:
        name = str(source["recording_id"].item())
        audio = Path(str(source["wav"].item()))
        rotations = np.stack([source[k] for k in ("recorded", "separated", "limb")])
    manifest = PROJECT_ROOT / "manifests/emotion_audit/emotion_ready/beat_test.jsonl"
    row, = (r for r in read_jsonl(manifest) if r["recording_id"] == name)
    if not audio.samefile(row["audio_path"]):
        raise ValueError("The source WAV does not match the audited recording")
    rate, samples = wavfile.read(audio)
    n = rotations.shape[1]
    if (rotations.shape != (3, n, len(JOINTS), 6) or n < 2 or not np.isfinite(rotations).all()
            or abs(len(samples) * FPS - n * rate) > rate):
        raise ValueError("Expected three complete, finite motion tracks aligned to the WAV")
    xyz, _, parents = skeleton(torch.from_numpy(rotations))
    speeds = wrist_speeds(xyz)
    points = project(xyz)
    # Fit one orthographic camera using the extrema across every method and frame.
    extent = points[..., :2]
    lo, hi = extent.min(axis=(0, 1, 2)), extent.max(axis=(0, 1, 2))
    scale = min(400 / (hi[0] - lo[0]), (PANEL_H - 50) / (hi[1] - lo[1]))
    points[..., :2] = (extent - (lo + hi) / 2) * scale
    points += np.array([[x, PANEL_H / 2, 0] for x in CENTERS])[:, None, None, :]
    return points, parents, speeds, row, audio


def backdrop(row, speeds):
    canvas = Image.new("RGB", (WIDTH * AA, HEIGHT * AA), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    n = speeds.shape[1] + 1
    duration = n / FPS
    label(draw, 36, 34, f"{row['emotion'].title()}   /   {row['recording_id'].split('/')[-1]}", 28, COLORS[0], True)
    label(draw, 720, 36, f"Held-out speaker {row['speaker_id']}     /     {FPS} Hz", 19, anchor="mm")
    line(draw, (36, 67), (WIDTH - 36, 67), "#314259")
    for center, name, color, note in zip(CENTERS, NAMES, COLORS, (
            "Motion capture", "Shared motion gain", "Body-part control")):
        label(draw, center, 95, name, 27, color, True, "mm")
        label(draw, center, 125, note, 18, anchor="mm")

    # One physical scale for both hands. Velocity samples fall on the boundaries
    # between adjacent poses and remain registered to the shared time axis.
    ceiling = max(.25, np.ceil(speeds.max() * 4) / 4)
    times = X0 + (X1 - X0) * np.arange(1, n) / n
    for second in [*range(0, max(0, int(duration) - 2), 5), duration]:
        x = X0 + (X1 - X0) * second / duration
        for top in Y0:
            line(draw, (x, top), (x, top + CHART_H), "#253A51")
        label(draw, x, 791, f"{second:g} s", 17, anchor="mm")
    for side, (top, title) in enumerate(zip(Y0, ("Left wrist", "Right wrist"))):
        label(draw, 36, top + 36, title, 22, COLORS[0], True)
        label(draw, 36, top + 65, "Speed (m/s)", 17)
        for y, v in ((top, ceiling), (top + CHART_H, 0)):
            line(draw, (X0, y), (X1, y), "#334A63")
            label(draw, X0 - 11, y, f"{v:g}", 16, anchor="rm")
        # Keep the shared-gain trace visible where both learned models overlap.
        for i in (0, 1, 2):
            values = top + CHART_H * (1 - speeds[i, :, side] / ceiling)
            curve = np.column_stack((times, values))
            draw.line((curve * AA).ravel().tolist(), COLORS[i], (4 if i == 1 else 2) * AA, joint="curve")
    return canvas.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def draw_frame(background, i, points, parents, speeds):
    image = background.copy()
    panel = Image.new("RGB", (AA * WIDTH, AA * PANEL_H), BACKGROUND)
    pen = ImageDraw.Draw(panel)
    for pose, color in zip(points[:, i], COLORS):
        body(pen, pose, parents, color)
    image.paste(panel.resize((WIDTH, PANEL_H), Image.Resampling.LANCZOS), (0, PANEL_TOP))
    draw = ImageDraw.Draw(image)
    frames = points.shape[1]
    t = (i + .5) / FPS
    draw.text((WIDTH - 36, 35), f"{t:04.1f} s   /   {frames / FPS:.1f} s",
              fill=COLORS[0], font=font(11, True), anchor="rm")
    # Interpolate both traces at the pose bin centre for the numeric readout.
    values = .5 * (speeds[:, max(0, i - 1)] + speeds[:, min(i, frames - 2)])
    for center, color, (left, right) in zip(CENTERS, COLORS, values):
        draw.text((center, 487), f"Left  {left:.2f}     Right  {right:.2f}    m/s",
                  fill=color, font=font(10, True), anchor="mm")
    x = round(X0 + (X1 - X0) * (i + .5) / frames)
    draw.line((x, Y0[0] - 6, x, Y0[-1] + CHART_H + 5), "#FAE59C", 2)
    return image


def render(path, output, ffmpeg):
    points, parents, speeds, row, audio = prepare(path)
    background = backdrop(row, speeds)
    frames = points.shape[1]
    still = min(frames - 1, FPS * (39 if row["emotion"] == "sadness" else 20))
    output.parent.mkdir(exist_ok=True, parents=True)
    command = [str(ffmpeg), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-i", str(audio),
               "-map", "0:v", "-map", "1:a", "-t", str(frames / FPS), "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-threads", "4",
               "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for i in range(frames):
            image = draw_frame(background, i, points, parents, speeds)
            if i == still:
                image.save(output.with_suffix(".png"))
            process.stdin.write(image.tobytes())
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    print(f"{row['recording_id']}  {frames} frames at {FPS} fps  {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", type=Path, default=find_ffmpeg())
    args = parser.parse_args()
    if not args.ffmpeg or args.output.suffix.lower() != ".mp4":
        parser.error("Provide an installed FFmpeg and an MP4 output path")
    torch.set_num_threads(2)
    render(args.input, args.output, args.ffmpeg)
