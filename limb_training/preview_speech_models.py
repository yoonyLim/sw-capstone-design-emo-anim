"""Compare recorded, direct and decoded speech motion on a fixed held-out excerpt.

Requires Pillow and FFmpeg with libx264 and AAC. The movie uses the same
root-relative rig and 15 Hz model outputs as the numerical evaluation.
"""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
import torch

from limb_training.config import PROJECT_ROOT
from limb_training.export_direct_speech import load as load_direct, predict
from limb_training.geometry import forward_kinematics, rotation_6d_to_matrix
from limb_training.speech_metrics import _rig, SMOOTH_SECONDS
from limb_training.speech_pairs import JOINTS, FPS, indices
from limb_training.train_direct_speech import read_pairs


RECORDING = "14/14_zhang_0_103_103"
START, STOP = 6, 24
FRAMES = (STOP - START) * FPS
WIDTH, HEIGHT, AA = 1440, 810, 2
COLORS = ("#E3EBF9", "#5FC3FF", "#6DE4BD")
MUTED = "#A4B6CD"
CENTERS = (256, 720, 1184)
X0, X1 = 214, 1392


def find_ffmpeg():
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        # Also support FFmpeg from the project's separate audio environment.
        binaries = Path.home() / "miniconda3/envs/audiomotion/Lib/site-packages/imageio_ffmpeg/binaries"
        return next(binaries.glob("ffmpeg*.exe"), None)


def skeleton(poses):
    parents, offsets, hands = _rig()
    # Extend each wrist by the canonical palm length. No finger motion is inferred.
    joints = json.loads((PROJECT_ROOT / "assets/skeletons/beat_skeleton.json").read_text())["joints"]
    tips = [joints[JOINTS[hand - 1] + 1] for hand in hands]
    palm_offsets = torch.tensor([joint["offset"] for joint in tips], dtype=offsets.dtype) * .01
    offsets = torch.cat((offsets, palm_offsets))
    seq = rotation_6d_to_matrix(poses.double())
    fixed = torch.eye(3, dtype=seq.dtype).expand(*seq.shape[:2], 1, 3, 3)
    matrices = torch.cat((fixed, seq, fixed, fixed), dim=2)
    xyz = forward_kinematics(matrices, offsets, parents + hands).numpy()
    speeds = np.linalg.norm(np.diff(xyz[:, :, hands], axis=1), axis=-1).mean(axis=2) * FPS
    speeds = gaussian_filter1d(speeds, sigma=SMOOTH_SECONDS * FPS, axis=1)
    return xyz, speeds, parents + hands


def project(xyz):
    # One orthographic camera for every frame and every model.
    yaw, pitch = np.radians([31, 13])
    x, y, z = np.moveaxis(np.asarray(xyz), -1, 0)
    depth = x * np.sin(yaw) + z * np.cos(yaw)
    right = x * np.cos(yaw) - z * np.sin(yaw)
    down = depth * np.sin(pitch) - y * np.cos(pitch)
    return np.stack([right * 378 + 21, down * 378 + 475,
                     depth * np.cos(pitch) + y * np.sin(pitch)], axis=-1)


@lru_cache(None)
def font(size, bold):
    for name in (("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size * AA)
        except OSError:
            pass
    raise RuntimeError("Install Segoe UI or DejaVu Sans for the preview labels")


def label(draw, x, y, text, size=19, color=MUTED, bold=False, anchor="lm"):
    draw.text((x * AA, y * AA), text, color, font(size, bold), anchor=anchor)


def line(draw, a, b, color, width=1):
    draw.line(tuple(float(i) * AA for point in (a, b) for i in point[:2]), color, int(width * AA))


def dot(draw, p, radius, color):
    x, y = p[:2]
    draw.ellipse(tuple(float(v) * AA for v in (x - radius, y - radius, x + radius, y + radius)), color)


def background(samples, speed):
    image = Image.new("RGB", (WIDTH * AA, HEIGHT * AA), "#0A1322")
    draw = ImageDraw.Draw(image)
    label(draw, 36, 48, "Speech-driven gestures", 38, COLORS[0], True)
    label(draw, 1404, 34, "BEAT   /   HELD-OUT SPEAKER 14", 17, COLORS[0], True, "rm")
    label(draw, 1404, 62, f"{RECORDING.split('/')[-1]}     /     06–24 s     /     {FPS} Hz", anchor="rm")
    for center, color, title, subtitle in zip(CENTERS, COLORS, ("Recorded", "Direct", "Latent"),
                                            ("Motion capture", "Audio to rotations", "Audio to autoencoder codes")):
        left = center - 222
        draw.rounded_rectangle((left * AA, 98 * AA, (center + 222) * AA, 574 * AA), 14 * AA, "#101F33")
        dot(draw, (left + 28, 134), 6, color)
        label(draw, left + 47, 133, title, 28, color, True)
        label(draw, left + 46, 168, subtitle)
        for t in np.linspace(-.36, .36, 9):
            for a, b in [((-.36, -.14, t), (.36, -.14, t)), ((t, -.14, -.36), (t, -.14, .36))]:
                p, q = project([a, b]) + [center, 0, 0]
                line(draw, p, q, "#253951")
    label(draw, 36, 619, "Speech", 21, COLORS[0], True)
    label(draw, 36, 699, "Wrist speed", 21, COLORS[0], True)
    label(draw, 36, 732, "Both hands, m/s", 17)
    # A single common speed scale preserves differences in magnitude.
    ceiling = np.ceil(speed.max() * 4) / 4
    for y, value in ((674, ceiling), (761, 0)):
        line(draw, (X0, y), (X1, y), "#304159")
        label(draw, X0 - 12, y, f"{value:g}", 16, anchor="rm")
    for second in range(START, STOP + 1, 3):
        x = X0 + (X1 - X0) * (second - START) / (STOP - START)
        line(draw, (x, 664), (x, 768), "#253951")
        label(draw, x, 787, f"{second} s", 16, anchor="mm")
    # Use absolute PCM peaks for display. The muxed speech is never normalized.
    samples = np.abs(samples.astype(np.float64))
    peaks = np.array([segment.max() for segment in np.array_split(samples, (X1 - X0) // 3)])
    for x, height in zip(np.linspace(X0, X1, len(peaks)), 32 * peaks / max(peaks.max(), 1e-8)):
        line(draw, (x, 621 - max(1, height)), (x, 621 + max(1, height)), "#A1B6D1", 2)
    for values, color in zip(speed, COLORS):
        points = np.stack((np.linspace(X0, X1, len(values)), 761 - values * 87 / ceiling), axis=-1)
        draw.line((points * AA).ravel().tolist(), color, 2 * AA, joint="curve")
    return image


def body(draw, pose, parents, color):
    # Depth-sort the limb segments and draw articulated wrist/palm markers.
    order = sorted(range(1, len(pose)), key=lambda i: pose[i, 2] + pose[parents[i], 2])
    for i in order:
        a, b = pose[parents[i]], pose[i]
        width = 11 if i < 6 else 9
        line(draw, a, b, "#0C1726", width + 4)
        line(draw, a, b, color, width)
        for point in (a, b):
            dot(draw, point, width / 2, color)
    for i in (10, 11, 12, 14, 15, 16):
        dot(draw, pose[i], 8, color)
        dot(draw, pose[i], 4, "#14253D")
    dot(draw, pose[0], 8, color)
    dot(draw, (pose[7] + pose[8]) * .5, 23, color)
    dot(draw, (pose[7] + pose[8]) * .5, 17, "#14253D")


def render(direct, latent, output, ffmpeg):
    data = read_pairs("test")
    index = data["recordings"].tolist().index(RECORDING)
    row = indices()[1]["test"][index]
    start = int(data["lengths"][:index].sum())
    span = slice(start, start + int(data["lengths"][index]))
    audio = data["speech"][span]
    target = torch.from_numpy(data["motion"][span]).reshape(-1, len(JOINTS), 6)
    # Infer on the full recording before trimming to avoid artificial clip boundaries.
    poses = torch.stack([target, predict(*direct, audio), predict(*latent, audio)])
    if len(audio) < STOP * FPS + 1 or not torch.isfinite(poses).all():
        raise ValueError("Invalid preview input or predictions")
    xyz, speeds, parents = skeleton(poses)
    points = project(xyz[:, START * FPS:STOP * FPS])
    points[:, :, :, 0] += np.asarray(CENTERS)[:, None, None]
    rate, samples = wavfile.read(row["audio_path"])
    if len(samples) < STOP * rate:
        raise ValueError("Incomplete source audio")
    # Velocity samples fall halfway between pose centers, on bin boundaries.
    base = background(samples[START * rate:STOP * rate], speeds[:, START * FPS - 1:STOP * FPS])
    output.parent.mkdir(exist_ok=True, parents=True)
    cmd = [str(ffmpeg), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-ss", str(START),
           "-t", str(STOP - START), "-i", row["audio_path"], "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for frame in range(FRAMES):
            image = base.copy()
            draw = ImageDraw.Draw(image)
            for pose, color in zip(points[:, frame], COLORS):
                body(draw, pose, parents, color)
            x = X0 + (X1 - X0) * (frame + .5) / FRAMES
            line(draw, (x, 590), (x, 765), "#FFC581", 2)
            dot(draw, (x, 592), 4, "#FFC581")
            process.stdin.write(image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).tobytes())
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, cmd)
    print(f"Rendered {RECORDING}, {START}-{STOP} s, {FRAMES} frames to {output}")


if __name__ == "__main__":
    from limb_training.train_latent_speech import load as load_latent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--latent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, default=find_ffmpeg())
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("Pass --ffmpeg or install imageio-ffmpeg")
    torch.set_num_threads(4)
    render(load_direct(args.direct), load_latent(args.latent), args.output, args.ffmpeg)
