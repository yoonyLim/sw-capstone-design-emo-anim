"""Render a complete held-out WAV and its three synchronized 15 Hz motion tracks.

Run python -m limb_training.preview_separated recording.npz comparison.mp4
The NPZ contains recorded, current, separated [T, 16, 6] and scalar strings
recording_id, wav. The source label is read from the audited test manifest.
"""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile
import torch

from limb_training.config import PROJECT_ROOT, read_jsonl
from limb_training.preview_speech_models import (
    AA, body, find_ffmpeg, font, label, line, project, skeleton,
)
from limb_training.speech_metrics import ACTIVE_SPEED, _rig
from limb_training.speech_pairs import FPS, JOINTS


WIDTH, HEIGHT = 1280, 720
X0, X1 = 214, WIDTH - 42
CENTERS = (224, 640, 1056)
COLORS = ("#E4ECF7", "#FDB677", "#61DFC1")
BACKGROUND = "#0C1726"
NAMES = ("Recorded", "Automatic", "Separated")


@torch.inference_mode()
def prepare(path):
    with np.load(path, allow_pickle=False) as source:
        name = str(source["recording_id"].item())
        audio = Path(str(source["wav"].item()))
        rotations = np.stack([source[k] for k in ("recorded", "current", "separated")])
    manifest = PROJECT_ROOT / "manifests/emotion_audit/emotion_ready/beat_test.jsonl"
    row, = (r for r in read_jsonl(manifest) if r["recording_id"] == name)
    if not audio.samefile(row["audio_path"]):
        raise ValueError("The WAV does not match the held-out recording")
    rate, samples = wavfile.read(audio)
    n = rotations.shape[1]
    if (rotations.shape != (3, n, len(JOINTS), 6) or n < 2 or not np.isfinite(rotations).all()
            or abs(len(samples) * FPS - n * rate) > rate):
        raise ValueError("Expected three complete, finite 15 Hz motion tracks aligned to the WAV")
    # The evaluation uses a fixed root and the same metric skeleton for all methods.
    xyz, filtered, parents = skeleton(torch.from_numpy(rotations))
    motion = np.diff(xyz[:, :, _rig()[-1]], axis=1)
    raw = np.linalg.norm(motion, axis=-1).mean(axis=2) * FPS
    points = project(xyz)
    extent = points[..., :2]
    lo, hi = extent.min(axis=(0, 1, 2)), extent.max(axis=(0, 1, 2))
    scale = min(362 / (hi[0] - lo[0]), 307 / (hi[1] - lo[1]))
    points[..., :2] = (extent - (lo + hi) / 2) * scale
    points += np.array([[x, 317, 0] for x in CENTERS])[:, None, None, :]
    return points, parents, raw, filtered, row, audio


def backdrop(row, raw, filtered):
    canvas = Image.new("RGB", (WIDTH * AA, HEIGHT * AA), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    n = raw.shape[1] + 1
    duration = n / FPS
    label(draw, 32, 34, f"{row['emotion'].title()}   /   {row['recording_id'].split('/')[-1]}", 27, COLORS[0], True)
    label(draw, 638, 36, f"Held-out speaker {row['speaker_id']}     /     {FPS} Hz", 19, anchor="mm")
    line(draw, (32, 67), (1248, 67), "#314259")
    for center, name, color, note in zip(CENTERS, NAMES, COLORS, (
            "Motion capture", "Emotion inside the audio network", "Timing, activity and emotion branches")):
        label(draw, center, 95, name, 26, color, True, "mm")
        label(draw, center, 125, note, 18, anchor="mm")
    # A single speed scale and a common playhead. Differenced samples lie on
    # bin boundaries at 1/FPS, 2/FPS, ..., (n-1)/FPS.
    label(draw, 32, 529, "Wrist speed", 19, COLORS[0], True)
    label(draw, 32, 556, "Smoothed, m/s", 16)
    ceiling = max(.25, np.ceil(filtered.max() * 4) / 4)
    for y, v in ((505, ceiling), (580, 0)):
        line(draw, (X0, y), (X1, y), "#334A63")
        label(draw, X0 - 10, y, f"{v:g}", 15, anchor="rm")
    for second in [*range(0, max(0, int(duration) - 2), 5), duration]:
        x = X0 + (X1 - X0) * second / duration
        line(draw, (x, 505), (x, 672), "#23374C")
        label(draw, x, 694, f"{second:g} s", 16, anchor="mm")
    times = X0 + (X1 - X0) * np.arange(1, n) / n
    label(draw, 32, 618, "Active", 19, COLORS[0], True)
    label(draw, 32, 645, f"> {ACTIVE_SPEED:.2f} m/s", 16)
    for i, color in enumerate(COLORS):
        curve = np.stack([times, 580 - filtered[i] * 75 / ceiling], axis=-1)
        draw.line((curve * AA).ravel().tolist(), color, 2 * AA, joint="curve")
        # Score wrist motion after applying the gate.
        active = raw[i] > ACTIVE_SPEED
        y = 607 + 24 * i
        label(draw, X0 - 11, y, f"{active.mean():.1%}", 16, color, True, "rm")
        line(draw, (X0, y), (X1, y), "#2A4059", 11)
        edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
        for start, stop in edges.reshape(-1, 2):
            a, b = X0 + (X1 - X0) * (np.array([start, stop]) + .5) / n
            line(draw, (a, y), (b, y), color, 11)
    return canvas.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def render(path, output, ffmpeg):
    points, parents, raw, filtered, row, audio = prepare(path)
    background = backdrop(row, raw, filtered)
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
            image = background.copy()
            # Keep the static text and chart pre-rendered. Supersample the
            # animated upper-body rig within the same camera for all tracks.
            panel = Image.new("RGB", (AA * WIDTH, AA * 354), BACKGROUND)
            pen = ImageDraw.Draw(panel)
            for pose, color in zip(points[:, i], COLORS):
                body(pen, pose - [0, 141, 0], parents, color)
            image.paste(panel.resize((WIDTH, 354), Image.Resampling.LANCZOS), (0, 141))
            draw = ImageDraw.Draw(image)
            t = (i + .5) / FPS
            draw.text((1245, 35), f"{t:04.1f} s   /   {frames / FPS:.1f} s",
                      fill=COLORS[0], font=font(11, True), anchor="rm")
            x = round(X0 + (X1 - X0) * (i + .5) / frames)
            draw.line((x, 499, x, 667), "#FAE59C", 2)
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
