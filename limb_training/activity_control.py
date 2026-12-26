"""Post-hoc control: shift only the two activity outputs, keeping speech-to-code timing fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from limb_training.config import file_hash
from limb_training.evaluate_activity import active_labels, add_counts, paired
from limb_training.speech_metrics import evaluate
from limb_training.speech_pairs import JOINTS
from limb_training.train_activity_speech import load
from limb_training.train_direct_speech import read_pairs, smooth


@torch.inference_mode()
def run(path, report_path):
    report = json.loads(report_path.read_text())
    model = report["models"]["activity"]
    if file_hash(path) != model["checkpoint"]:
        raise ValueError("Activity checkpoint changed")
    net, c = load(path)
    data = read_pairs(report["split"])
    if str(data["manifest"]) != report["manifest"]:
        raise ValueError("Evaluation recordings changed")
    target = data["motion"].reshape(-1, len(JOINTS), 6)
    lengths = data["lengths"]
    outputs = []
    for speech in np.split(data["speech"], np.cumsum(lengths)[:-1]):
        x = ((torch.from_numpy(speech) - c["xm"]) / c["xs"]).T[None]
        codes, scores = net.latent.audio(x), net.head(x)
        shifted = scores.roll(len(speech) // 2, dims=2)
        y = smooth(net.decode(codes, shifted))[0].T
        outputs.append((y * c["ys"] + c["ym"]).reshape(-1, len(JOINTS), 6).numpy())
    pred = np.concatenate(outputs)
    ref = c["ym"].numpy().reshape(len(JOINTS), 6)
    result = evaluate(pred, target, ref, lengths, data["speakers"], data["recordings"])
    add_counts(result, active_labels(pred, lengths), active_labels(target, lengths))
    for row in result["per_recording"]:
        row["audio_gain"] = None
    comparison = paired(result, model["aligned"])
    return dict(split=report["split"], manifest=report["manifest"], checkpoint=model["checkpoint"],
                diagnostic="Roll the two head outputs together by half a recording and keep the latent track fixed.",
                shifted_head=result, aligned_minus_shifted_head=comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = run(args.checkpoint, args.report)
    (args.report.parent / "head_control.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result["shifted_head"]["summary"], indent=2))
    print(result["aligned_minus_shifted_head"]["summary"]["pause_f1"])
