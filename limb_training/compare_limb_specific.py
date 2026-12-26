"""Run the frozen limb models, previous baseline and matched controls on identical recordings."""
import json

import numpy as np
import torch

from limb_training.config import PROJECT_ROOT, file_hash, read_jsonl
from limb_training.eval_limb_specific import MODELS, SWAPS, SEEDS, evaluate, main as combine
from limb_training.evaluate_emotional_direct import shuffle_indices
from limb_training.limb_specific import ROOT, load, audio_codes, condition, decode, apply_filter
from limb_training.part_targets import describe
from limb_training.separated import branches, intensity, synthesize
from limb_training.speech_pairs import JOINTS
from limb_training.train_direct_speech import read_pairs
from limb_training.train_emotional_direct import conditions, matched, vectors


@torch.inference_mode()
def compare_one(seed, data, cache, centers):
    net, ck, previous, control, params = load(seed)
    cfg = previous[3]["settings"]
    if set(cache["speakers"]) & set(cfg["train_speakers"] + cfg["validation_speakers"]):
        raise ValueError("Test speakers overlap with model selection")
    codes = vectors("embedding", cache)
    permutation = shuffle_indices(cache["speakers"])
    outputs = {name: np.empty((len(data["motion"]),16,6), dtype=np.float32) for name in MODELS + SWAPS}
    manifest = PROJECT_ROOT / "manifests/emotion_audit/emotion_ready/beat_test.jsonl"
    rows = {r["recording_id"]:r for r in read_jsonl(manifest)}
    examples = {"6/6_carla_0_81_81":"sadness", "6/6_carla_0_65_65":"happiness"}
    endpoints = {k:[] for k in ("limb","off","global","shuffled")}
    offset = 0
    for i, (name, length) in enumerate(zip(cache["recordings"], data["lengths"])):
        sl = slice(offset, offset+length)
        x, code = data["speech"][sl], codes[i]
        base, scores = branches(previous, x)
        outputs["separated"][sl] = synthesize(base, scores, code, control)
        z = audio_codes(net, ck, x)
        inputs = np.stack([code, np.zeros_like(code), codes[permutation[i]], *centers.values()])
        adapted = condition(z, inputs, params)
        if not torch.equal(adapted[1], z[0]):
            raise ValueError("Zero embedding must be an exact bypass")
        raw = decode(net, adapted, full=True)
        for j, key in enumerate(("limb","off","shuffled",*centers)):
            if key in endpoints:
                full = apply_filter(raw[j], scores, control)
                endpoints[key].append(describe(full))
                outputs[key][sl] = full[:,JOINTS]
            else:
                upper = raw[j].reshape(-1,75,6)[:,JOINTS].reshape(-1,96)
                outputs[key][sl] = apply_filter(upper, scores, control)
        gain = control["gain"] * intensity(control["weights"], code)
        global_motion = apply_filter(raw[1], scores, control, gain)
        outputs["global"][sl] = global_motion[:,JOINTS]
        endpoints["global"].append(describe(global_motion))
        if seed == 2026 and name in examples:
            if examples[name] != rows[name]["emotion"]:
                raise ValueError("Example annotation changed")
            folder = ROOT/"examples"
            folder.mkdir(exist_ok=True)
            np.savez(folder/(examples[name]+".npz"), recorded=data["motion"][sl].reshape(-1,16,6),
                     separated=outputs["separated"][sl], limb=outputs["limb"][sl],
                     recording_id=name, wav=rows[name]["audio_path"], activity_logit=scores)
        offset += length
        if (i+1)%50==0:
            print(seed, i+1, offset, flush=True)
    if offset != len(data["motion"]):
        raise ValueError("Incomplete evaluation")
    dest = ROOT/str(seed)/"test"
    dest.mkdir(exist_ok=True)
    np.savez(dest/"endpoints.npz", recordings=cache["recordings"], speakers=cache["speakers"],
             **{k+"_"+m:np.stack([v[m] for v in vals]) for k,vals in endpoints.items() for m in vals[0]})
    evaluate(seed, data, cache, outputs, dest)
    provenance = dict(model=file_hash(dest.parent/"limb.pt"), sources=control["sources"],
                      autoencoder=ck["settings"]["autoencoder"], latent=params["latent_sha256"],
                      activity_epoch=previous[3]["validation"]["epoch"], latent_epoch=ck["validation"]["epoch"],
                      gain=control["gain"], alpha=control["alpha"], threshold=control["threshold"])
    (dest/"provenance.json").write_text(json.dumps(provenance, indent=2))
    print("Completed", seed, offset, flush=True)


def main():
    torch.set_num_threads(4)
    training = conditions("train")
    codes = vectors("embedding", training)
    means = {name: codes[training["labels"] == list(training["class_order"]).index(name)].mean(0) for name in SWAPS}
    for seed in SEEDS:
        load(seed)
    cache = conditions("test")
    data = matched(read_pairs("test"), cache)
    for seed in SEEDS:
        compare_one(seed, data, cache, means)
    combine()


if __name__ == "__main__":
    main()
