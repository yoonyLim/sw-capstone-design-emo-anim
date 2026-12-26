"""Render a synchronized held-out comparison and a print figure of actual poses.

The video and the diagram share an orthographic camera and a root-relative rig.
Activity is determined from the generated wrist positions, never the model's
internal gate. The diagram samples three preselected 15 Hz bin centers.
"""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.io import wavfile
import torch

from limb_training.config import PROJECT_ROOT
from limb_training.export_direct_speech import load as load_direct, predict
from limb_training.preview_speech_models import (
    AA, FRAMES, RECORDING, START, STOP, body, dot, find_ffmpeg, label, line, project, skeleton,
)
from limb_training.speech_metrics import ACTIVE_SPEED, _rig
from limb_training.speech_pairs import FPS, JOINTS, indices
from limb_training.train_direct_speech import read_pairs
from limb_training.train_latent_speech import load as load_latent


WIDTH, HEIGHT = 1600, 900
CENTERS = (215, 605, 995, 1385)
MODELS = ("Recorded", "Direct", "Latent", "Activity")
TIMES = (6.5, 12.5, 18.5)
COLORS = ("#E8F0FD", "#72C8FF", "#C4ACFA", "#5CE0BF")
INK = ("#253451", "#005E9C", "#6A42A4", "#00725E")
MUTED = "#AEBCD0"
X0, X1 = 293, 1548


@torch.inference_mode()
def excerpt(direct, latent, activity):
    data = read_pairs("test")
    index = data["recordings"].tolist().index(RECORDING)
    row = indices()[1]["test"][index]
    start = int(data["lengths"][:index].sum())
    span = slice(start, start + int(data["lengths"][index]))
    features = data["speech"][span]
    target = torch.from_numpy(data["motion"][span]).reshape(-1, len(JOINTS), 6)
    # Inference and smoothing precede trimming, just as in the test evaluation.
    poses = torch.stack([target, *(predict(*m, features) for m in (direct, latent, activity))])
    return prepare_poses(poses, row["audio_path"])


def prepare_poses(poses, audio_path):
    if not torch.isfinite(poses).all() or poses.shape[1] < STOP * FPS + 1:
        raise ValueError("Incomplete excerpt or nonfinite poses")
    xyz, smoothed, parents = skeleton(poses)
    a, b = START * FPS, STOP * FPS
    # Speed belongs to the midpoint of adjacent poses. The interval ending at
    # the displayed pose has the nearest preceding velocity sample in time.
    change = np.diff(xyz[:, a - 1:b, _rig()[-1]], axis=1)
    speed = np.linalg.norm(change, axis=-1).mean(axis=2) * FPS
    points = project(xyz[:, a:b])
    # Fit once over every model and frame, preserving one fixed camera scale.
    lower = points[:, :, :, :2].min(axis=(0, 1, 2))
    upper = points[:, :, :, :2].max(axis=(0, 1, 2))
    origin = (lower + upper) / 2
    scale = min(322 / (upper[0] - lower[0]), 323 / (upper[1] - lower[1]))
    points[..., :2] = (points[..., :2] - origin) * scale
    return points, parents, speed, smoothed[:, a - 1:b], audio_path


def print_pose(draw, pose, parents, color):
    order = sorted(range(1, len(pose)), key=lambda i: pose[i, 2] + pose[parents[i], 2])
    for i in order:
        a, b = pose[parents[i]], pose[i]
        width = 5 if i < 6 else 4
        line(draw, a, b, "white", width + 2)
        line(draw, a, b, color, width)
        for point in (a, b):
            dot(draw, point, width / 2, color)
    for i in (10, 11, 12, 14, 15, 16):
        dot(draw, pose[i], 4, color)
        dot(draw, pose[i], 1.8, "white")
    dot(draw, pose[0], 3.7, color)
    head = (pose[7] + pose[8]) * .5
    dot(draw, head, 10, color)
    dot(draw, head, 7.4, "white")


def diagram(path, points, parents, speed, names=MODELS):
    # The 1920 x 1260 raster is 16 x 10.5 cm at ~305 dpi.
    width, height = 960, 630
    image = Image.new("RGB", (width * AA, height * AA), "white")
    draw = ImageDraw.Draw(image)
    centers = (192, 411, 630, 849)
    label(draw, 39, 19, "Time", 18, INK[0], True, "mm")
    for center, name, color in zip(centers, names, INK):
        label(draw, center, 18, name, 20, color, True, "mm")
    line(draw, (0, 39), (width, 39), "#8898AA", 1.3)
    for x in (82, 301.5, 520.5, 739.5):
        line(draw, (x, 40), (x, 629), "#D8DFE8", 1)
    for r, time in enumerate(TIMES):
        frame = int(time * FPS) - START * FPS
        y = 126 + 197 * r
        label(draw, 39, y + 9, f"{time:g} s", 18, INK[0], True, "mm")
        for i, center in enumerate(centers):
            pose = points[i, frame] * [.435, .435, 1] + [center, y, 0]
            print_pose(draw, pose, parents, INK[i])
            label(draw, center, y + 91, f"{speed[i, frame]:.3f} m/s", 16,
                  INK[i], False, "mm")
        if r < len(TIMES) - 1:
            line(draw, (0, y + 110), (width, y + 110), "#B3C0CF", 1)
    image.save(path, dpi=(304.8, 304.8))


def background(samples, speed, smoothed, names=MODELS, title="Speech and gesture activity",
               subtitles=("Motion capture", "Speech to rotations", "Speech to motion codes",
                          "Activity-conditioned motion")):
    image = Image.new("RGB", (WIDTH * AA, HEIGHT * AA), "#091220")
    draw = ImageDraw.Draw(image)
    label(draw, 34, 48, title, 40, COLORS[0], True)
    label(draw, 1565, 34, "BEAT     /     HELD-OUT SPEAKER 14", 17, COLORS[0], True, "rm")
    label(draw, 1565, 65, f"{RECORDING.split('/')[-1]}     /     06–24 s     /     {FPS} Hz", 18,
          MUTED, False, "rm")
    for center, color, name, detail in zip(CENTERS, COLORS, names, subtitles):
        draw.rounded_rectangle(((center - 185) * AA, 100 * AA, (center + 185) * AA, 555 * AA),
                               radius=15 * AA, fill="#112037")
        dot(draw, (center - 156, 134), 6, color)
        label(draw, center - 139, 132, name, 29, color, True)
        label(draw, center - 139, 167, detail, 19)
    label(draw, 36, 605, "Speech", 22, COLORS[0], True)
    label(draw, 36, 639, "Original audio", 18)
    peaks = np.abs(samples.astype(np.float64))
    peaks = np.array([seg.max() for seg in np.array_split(peaks, (X1 - X0) // 3)])
    for x, h in zip(np.linspace(X0, X1, len(peaks)), 25 * peaks / max(peaks.max(), 1e-8)):
        line(draw, (x, 610 - max(1, h)), (x, 610 + max(1, h)), "#A5BEDC", 2)
    for second in range(START, STOP + 1, 3):
        x = X0 + (X1 - X0) * (second - START) / (STOP - START)
        line(draw, (x, 647), (x, 850), "#2C415B")
        label(draw, x, 874, f"{second} s", 17, anchor="mm")
    # Mean speed across the wrists. Use one scale for all smoothed traces.
    ceiling = max(.25, np.ceil(smoothed.max() * 4) / 4)
    for y, value in ((659, ceiling), (741, 0)):
        line(draw, (X0, y), (X1, y), "#334C69")
        label(draw, X0 - 12, y, f"{value:g}", 16, anchor="rm")
    label(draw, 36, 683, "Wrist speed", 22, COLORS[0], True)
    label(draw, 36, 717, "Smoothed mean (m/s)", 18)
    for trace, color in zip(smoothed, COLORS):
        pts = np.stack([np.linspace(X0, X1, len(trace)), 741 - trace / ceiling * 82], axis=-1)
        draw.line((pts * AA).ravel().tolist(), color, width=2 * AA, joint="curve")
    label(draw, 36, 786, "Active intervals", 22, COLORS[0], True)
    label(draw, 36, 819, f"Raw mean > {ACTIVE_SPEED:.2f} m/s", 18)
    for i, color in enumerate(COLORS):
        y = 767 + 22 * i
        line(draw, (X0, y), (X1, y), "#293D58", 11)
        mask = speed[i] > ACTIVE_SPEED
        bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for a, b in bounds.reshape(-1, 2):
            left, right = X0 + (X1 - X0) * np.array([a, b]) / FRAMES
            line(draw, (left, y), (right, y), color, 11)
        label(draw, X0 - 12, y, f"{mask.mean():.1%}", 16, color, True, "rm")
    return image


def render(direct, latent, activity, output, ffmpeg):
    render_comparison(excerpt(direct, latent, activity), output, ffmpeg)


def render_comparison(prepared, output, ffmpeg, names=MODELS, **titles):
    points, parents, speed, smoothed, source = prepared
    output.parent.mkdir(exist_ok=True, parents=True)
    diagram(output.with_suffix(".png"), points, parents, speed, names)
    rate, samples = wavfile.read(source)
    if len(samples) < STOP * rate:
        raise ValueError("Incomplete source audio")
    base = background(samples[START * rate:STOP * rate], speed, smoothed, names, **titles)
    points += np.array([[x, 374, 0] for x in CENTERS])[:, None, None, :]
    cmd = [str(ffmpeg), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-ss", str(START),
           "-t", str(STOP - START), "-i", source, "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for frame in range(FRAMES):
            image = base.copy()
            draw = ImageDraw.Draw(image)
            for pose, color in zip(points[:, frame], COLORS):
                body(draw, pose, parents, color)
            x = X0 + (X1 - X0) * (frame + .5) / FRAMES
            line(draw, (x, 574), (x, 849), "#FFBD6A", 2)
            dot(draw, (x, 574), 4, "#FFBD6A")
            process.stdin.write(image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).tobytes())
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, cmd)
    print(f"{RECORDING} from {START} to {STOP} s, {FRAMES} frames. Saved {output} and {output.with_suffix('.png')}")


if __name__ == "__main__":
    from limb_training.train_activity_speech import load as load_activity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", type=Path, default=PROJECT_ROOT / "runs/direct_speech/multiscale/best.pt")
    parser.add_argument("--latent", type=Path, default=PROJECT_ROOT / "runs/latent_speech/multiscale/best.pt")
    parser.add_argument("--activity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, default=find_ffmpeg())
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("Pass --ffmpeg or install imageio-ffmpeg")
    if args.output.suffix.lower() != ".mp4":
        parser.error("The output video must have an .mp4 suffix")
    torch.set_num_threads(4)
    render(load_direct(args.direct), load_latent(args.latent), load_activity(args.activity),
           args.output, args.ffmpeg)
