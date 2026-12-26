"""Evaluate both frozen models without any selection on held-out motion."""
import json

import numpy as np
import torch

from limb_training.config import PROJECT_ROOT, file_hash, read_jsonl
from limb_training.evaluate_emotional_direct import shuffle_indices
from limb_training.evaluate_separated import MODELS, SWAPS, SEEDS, evaluate, main as combine
from limb_training.separated import amplify, branches, hold, load_separated, scale_motion, timing_folder
from limb_training.train_direct_speech import read_pairs
from limb_training.train_emotional_direct import conditions, load, matched, predict, vectors
from limb_training.train_separated_activity import OUT


@torch.inference_mode()
def compare_one(seed, data, cache, centers):
    models, config = load_separated(seed)
    previous = load(timing_folder(seed) / "embedding/best.pt")
    if (previous[1]["settings"]["seed"] != seed or previous[1]["settings"]["condition"] != "embedding"
            or set(cache["speakers"]) & set(models[3]["settings"]["train_speakers"] + models[3]["settings"]["validation_speakers"])):
        raise ValueError("Wrong automatic model or overlapping speaker")
    codes = vectors("embedding", cache)
    permutation = shuffle_indices(cache["speakers"])
    n = len(data["motion"])
    outputs = {name: np.empty((n,16,6), dtype=np.float32) for name in MODELS + SWAPS}
    manifest = PROJECT_ROOT / "manifests/emotion_audit/emotion_ready/beat_test.jsonl"
    rows = {r["recording_id"]:r for r in read_jsonl(manifest)}
    examples = {"6/6_carla_0_81_81":"sadness", "6/6_carla_0_65_65":"happiness"}
    offset = 0
    for i, (name, length) in enumerate(zip(cache["recordings"], data["lengths"])):
        sl = slice(offset, offset + length)
        x = data["speech"][sl]
        base, scores = branches(models, x)
        filtered = hold(base, scores, config["threshold"], config["alpha"])
        outputs["current"][sl] = predict(*previous, x, codes[i]).reshape(-1,16,6)
        outputs["audio"][sl] = base.reshape(-1,16,6)
        # Both component removals keep the same global validation gain.
        outputs["activity"][sl] = scale_motion(filtered, config["gain"])
        outputs["emotion"][sl] = amplify(base, codes[i], config)
        outputs["separated"][sl] = amplify(filtered, codes[i], config)
        outputs["shuffled"][sl] = amplify(filtered, codes[permutation[i]], config)
        for key, vector in centers.items():
            outputs[key][sl] = amplify(filtered, vector, config)
        if seed == 2026 and name in examples:
            if examples[name] != rows[name]["emotion"]:
                raise ValueError("Example annotation changed")
            folder = OUT/"examples"
            folder.mkdir(exist_ok=True)
            np.savez(folder/(examples[name]+".npz"), recorded=data["motion"][sl].reshape(-1,16,6),
                     current=outputs["current"][sl], separated=outputs["separated"][sl],
                     recording_id=name, wav=rows[name]["audio_path"], activity_logit=scores)
        offset += length
    if offset != n:
        raise ValueError("Incomplete evaluation")
    print("Completed generation", seed, offset, flush=True)
    dest = OUT / str(seed) / "test"
    evaluate(seed, data, cache, outputs, dest)
    provenance = dict(model=file_hash(dest.parent/"separated.pt"), sources=config["sources"],
                      activity_epoch=models[3]["validation"]["epoch"],
                      timing_epoch=models[1]["validation"]["epoch"],
                      current_epoch=previous[1]["validation"]["epoch"],
                      gain=config["gain"], alpha=config["alpha"], threshold=config["threshold"],
                      controls="All separated variants use the calibrated base gain. Activity removes the "
                               "embedding, emotion removes the activity filter. Audio is the unmodified timing network.")
    (dest/"provenance.json").write_text(json.dumps(provenance, indent=2))


def main():
    torch.set_num_threads(4)
    training = conditions("train")
    codes = vectors("embedding", training)
    means = {name: codes[training["labels"] == list(training["class_order"]).index(name)].mean(0) for name in SWAPS}
    # Require both validation-selected systems to be frozen prior to scoring.
    for seed in SEEDS:
        load_separated(seed)
    cache = conditions("test")
    data = matched(read_pairs("test"), cache)
    for seed in SEEDS:
        compare_one(seed, data, cache, means)
    combine()


if __name__ == "__main__":
    main()
