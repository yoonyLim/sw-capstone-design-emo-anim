"""Render the complete first scripted Sadness take from the fixed Unity panel."""
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from limb_training.emotion_motion_eval import _wrists
from limb_training.speech_metrics import FPS, SMOOTH_SECONDS
from limb_training.train_direct_speech import read_pairs
from limb_training.unity_motion_eval import PANEL, panel, read_playback


def main():
    torch.set_num_threads(4)
    take = next(item for item in panel() if item["emotion"] == "sadness")
    i = take["index"]
    data = read_pairs("test")
    j, = np.flatnonzero(data["recordings"] == take["recording"])
    offset = sum(data["lengths"][:j])
    n = int(data["lengths"][j])
    reference = data["motion"][offset:offset+n]
    paired = read_playback(PANEL / f"{i}.bin", 4*n)
    def signal(rotations):
        xyz = _wrists(rotations, n)
        speed = np.linalg.norm(np.diff(xyz, axis=0), axis=2).mean(1) * FPS
        return gaussian_filter1d(speed, SMOOTH_SECONDS * FPS)
    truth = signal(reference)
    times = (np.arange(n-1) + 1) / FPS
    values = json.loads((PANEL / "per_recording.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 11, "axes.unicode_minus": False})
    fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, bottom=.16, top=.77, right=.968, hspace=.46)
    fig.text(.08, .93, "Sadness 녹음에서 관찰한 손목 속도 변화", fontsize=19, weight="bold", color="#172840")
    fig.text(.08, .87, f"{take['recording']}    |    {n/FPS:g}초 전체 구간    |    양손 평균 속도 (m/s)    |    회색 영역은 Motion Capture 원본", color="#455565")
    for ax, poses, mode, title, color in zip(axs, paired, ["audio", "embedding"],
            ["같은 데이터로 학습한 Audio only", "자동으로 추출한 Emotion Embedding 적용"], ["#17639b", "#b34618"]):
        trace = signal(poses)
        corr = np.corrcoef(trace, truth)[0, 1]
        span = (times >= 38) & (times < 40)
        print(mode, "38–40 s, mean smoothed wrist speed, recorded and generated", truth[span].mean(), trace[span].mean())
        assert abs(corr - values["unity_" + mode][i]["timing_corr"]) < 1e-6
        ax.set_title(title, loc="left", fontweight="bold", color=color, pad=9)
        ax.set_title(f"속도 상관계수   {corr:.3f}", loc="right", fontsize=11, pad=9)
        ax.fill_between(times, 0, truth, color="#c5ced7")
        ax.plot(times, truth, color="#697681", lw=1)
        ax.plot(times, trace, color=color, lw=1.7)
        ax.set_xlim(0, n/FPS)
        ax.set_ylim(bottom=0)
        ax.set_xticks(np.arange(0, n/FPS+1, 6))
        ax.grid(axis="y", color="#dae1e8", lw=.6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#536376", pad=6)
    axs[1].set_xlabel("재생 시간 (초)", labelpad=7)
    fig.savefig(PANEL.parent / "sadness_timing.png", dpi=145)


if __name__ == "__main__":
    main()
