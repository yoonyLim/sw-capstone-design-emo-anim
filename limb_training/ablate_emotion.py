"""Hold the learned motion weights and WAV fixed while switching the inferred code off."""
import json

import numpy as np
import torch

from limb_training import emotion_motion_eval as motion, speech_metrics
from limb_training import export_direct_speech as original
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.evaluate_activity import active_labels, add_counts
from limb_training.speech_pairs import JOINTS
from limb_training.train_direct_speech import read_pairs
from limb_training.train_emotional_direct import ROOT, conditions, matched, load, predict, vectors


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    inputs = conditions("test")
    data = matched(read_pairs("test"), inputs)
    lengths, speakers, names = [data[k] for k in ("lengths", "speakers", "recordings")]
    actual = data["motion"].reshape(-1, len(JOINTS), 6)
    truth = active_labels(actual, lengths)
    seqs = np.split(data["speech"], np.cumsum(lengths)[:-1])
    codes = vectors("embedding", inputs)
    result = {
        "protocol": "Fixed trained embedding networks, same recordings, no retraining or checkpoint selection. "
                    "All-zero code bypasses both bias-free affine modulations. It is not a Neutral label. "
                    "Raw smoothed 15 Hz outputs before Unity fades. Medians for timing and wrist error, "
                    "pooled pause F1, other quantities averaged equally over recordings.",
        "recordings": len(names), "speakers": np.unique(speakers).tolist(), "runs": {}
    }

    def evaluate(poses, ck):
        reference = ck["ym"].numpy().reshape(len(JOINTS), 6)
        scores = speech_metrics.evaluate(poses, actual, reference, lengths, speakers, names)
        add_counts(scores, active_labels(poses, lengths), truth)
        summary = scores["summary"]
        brief = {k: summary[k] for k in ("timing_corr", "wrist_error_mm", "baseline_wrist_error_mm")}
        brief["pause_f1"] = summary["pooled"]["pause_f1"]
        timing = np.array([s["timing_corr"] for s in scores["per_recording"]], dtype=float)
        if not np.isfinite(timing).all():
            raise ValueError("Missing timing correlation")
        brief["mean_timing"] = timing.mean()
        brief["mean_speed"] = np.mean([s["speed_m_s"] for s in scores["per_recording"]])
        return brief, timing

    prior = PROJECT_ROOT / "runs/direct_speech/multiscale/best.pt"
    if file_hash(prior) != json.loads(prior.with_name("test_metrics.json").read_text())["checkpoint"]:
        raise ValueError("Unexpected original Direct checkpoint")
    net, ck = original.load(prior)
    poses = np.concatenate([original.predict(net, ck, x).numpy() for x in seqs])
    result["original_direct"], legacy_timing = evaluate(poses, ck)
    del poses
    for folder in [ROOT, ROOT / "seed2027"]:
        checkpoint = folder / "embedding/best.pt"
        saved = json.loads((folder / "test/comparison.json").read_text(encoding="utf-8"))
        if file_hash(checkpoint) != saved["models"]["embedding"]["checkpoint"]:
            raise ValueError("Unexpected embedding checkpoint")
        net, ck = load(checkpoint)
        tracks, timing, report = {}, {}, {}
        for name, conditions_in in (("off", np.zeros_like(codes)), ("on", codes)):
            tracks[name] = np.concatenate([predict(net, ck, x, vec) for x, vec in zip(seqs, conditions_in)]).reshape(actual.shape)
            report[name], timing[name] = evaluate(tracks[name], ck)
        if abs(report["on"]["timing_corr"] - saved["models"]["embedding"]["summary"]["timing_corr"]) > 1e-5:
            raise ValueError("Could not reproduce saved timing score")
        report["on_minus_off"] = motion.swaps(tracks, lengths, speakers, names)["pairs"]["on_minus_off"]
        diff = timing["on"] - timing["off"]
        report["on_minus_off"].update(mean_timing=diff.mean(), timing_wins=int((diff > 0).sum()),
                                       median_absolute_timing_delta=np.median(abs(diff)))
        report["automatic_beats_original"] = int((timing["on"] > legacy_timing).sum())
        result["runs"][str(ck["settings"]["seed"])] = report
        del tracks
    out = ROOT / "unity/ablation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
