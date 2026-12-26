"""Compare matched audio-only, annotated-label and inferred-embedding Direct models.

Run `python -m limb_training.preview_emotional_direct` after all three training
runs finish. The excerpt is fixed to the same source and interval as the
earlier activity preview. Only the oracle path consumes an emotion label.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from limb_training.emotion_inputs import DEFAULT_DIR, encode_wav
from limb_training.preview_activity import prepare_poses, render_comparison
from limb_training.preview_speech_models import RECORDING, find_ffmpeg
from limb_training.speech_pairs import JOINTS, indices
from limb_training.train_direct_speech import read_pairs
from limb_training.train_emotional_direct import MODES, ROOT, conditions, load, predict, vectors


@torch.inference_mode()
def excerpt(root, condition_dir=DEFAULT_DIR, swap=False):
    cache = conditions("test", condition_dir)
    i = cache["recordings"].tolist().index(RECORDING)
    archive_index = cache["indices"][i]
    row = indices()[1]["test"][archive_index]
    data = read_pairs("test")
    if (row["recording_id"] != RECORDING or data["recordings"][archive_index] != RECORDING
            or cache["starts"][i] != 0):
        raise ValueError("Preview recording or starting time differs from the original")
    offset = data["lengths"][:archive_index].sum()
    span = slice(offset, offset + cache["stops"][i])
    features = data["speech"][span]
    target = torch.from_numpy(data["motion"][span]).reshape(-1, len(JOINTS), 6)
    # Verify the offline waveform-only path before using the identical cached
    # features from the matched test evaluation. The MLP uses the full WAV.
    np.testing.assert_allclose(encode_wav(row["audio_path"], condition_dir),
                               cache["embedding"][i], atol=1e-5, rtol=1e-5)
    poses = [target]
    if swap:
        # Use the same trained network throughout and replace only its global vector.
        model = load(root / "embedding" / "best.pt", condition_dir)
        train = conditions("train", condition_dir)
        codes = vectors("embedding", train)
        poses = []
        for label in (None, 0, 1, 3):
            code = (vectors("embedding", cache)[i] if label is None
                    else codes[train["labels"] == label].mean(axis=0))
            generated = predict(*model, features, code)
            poses.append(torch.from_numpy(generated).reshape_as(target))
        return prepare_poses(torch.stack(poses), row["audio_path"]), None
    for mode in MODES:
        net, ck = load(root / mode / "best.pt", condition_dir)
        history = json.loads((root / mode / "history.json").read_text(encoding="utf-8"))
        if ck["settings"]["condition"] != mode or len(history) != ck["settings"]["epochs"]:
            raise ValueError(f"Missing or incomplete {mode} run")
        # Run the entire recording before trimming to keep the temporal context.
        generated = predict(net, ck, features, vectors(mode, cache)[i])
        poses.append(torch.from_numpy(generated).reshape_as(target))
    emotion = str(cache["class_order"][cache["labels"][i]]).title()
    return prepare_poses(torch.stack(poses), row["audio_path"]), emotion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    parser.add_argument("--conditions", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ffmpeg", type=Path, default=find_ffmpeg())
    args = parser.parse_args()
    output = args.output or args.run_dir / ("same_audio.mp4" if args.swap else "comparison.mp4")
    if not args.ffmpeg or output.suffix.lower() != ".mp4":
        parser.error("Provide --ffmpeg and an MP4 output path")
    torch.set_num_threads(2)
    comparison, emotion = excerpt(args.run_dir, args.conditions, args.swap)
    if args.swap:
        render_comparison(
            comparison, output, args.ffmpeg,
            names=("Automatic", "Neutral", "Happiness", "Sadness"),
            title="Same speech, different emotion vectors",
            subtitles=("Vector from this recording", "Training class mean",
                       "Training class mean", "Training class mean"),
        )
        return
    render_comparison(
        comparison, output, args.ffmpeg,
        names=("Recorded", "Audio only", "Oracle", "Embedding"),
        title="Speech and emotion-conditioned gestures",
        subtitles=("Motion capture", "Acoustic features only",
                   f"Audio + true label ({emotion})", "Audio + inferred emotion vector"),
    )


if __name__ == "__main__":
    main()
