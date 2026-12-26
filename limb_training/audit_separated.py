"""Inspect where pause gains come from without refitting or reselecting the models."""
import json
import re

import numpy as np
from scipy.ndimage import maximum_filter1d
import torch

from limb_training.emotion_motion_eval import _wrists
from limb_training.evaluate_activity import classify
from limb_training.evaluate_separated import SEEDS, _measure, _metrics
from limb_training.separated import OUT, amplify, branches, hold, load_separated, timing_folder
from limb_training.speech_metrics import FPS, ACTIVE_SPEED
from limb_training.train_direct_speech import read_pairs
from limb_training.train_emotional_direct import conditions, load, matched, predict, vectors


def traces(poses, lens):
    wrists = _wrists(poses, sum(lens))
    for xyz in np.split(wrists,np.cumsum(lens)[:-1]):
        yield np.linalg.norm(np.diff(xyz,axis=0),axis=2).mean(1)*FPS > ACTIVE_SPEED


def totals(rows, gold, masks):
    counts = np.zeros(4,dtype=np.int64)
    shifted = np.zeros_like(counts)
    for p, y, mask in zip(rows,gold,masks):
        filtered = p[mask]
        actual = y[mask]
        counts += np.bincount(2*actual + filtered,minlength=4)
        shifted += np.bincount(2*actual + np.roll(filtered,len(filtered)//2),minlength=4)
    def stats(c):
        return classify(dict(zip(("tn","fp","fn","tp"),c.tolist())))
    scores = stats(counts)
    scores["shifted_pause_f1"] = stats(shifted)["pause_f1"]
    return scores


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cache = conditions("test")
    data = matched(read_pairs("test"), cache)
    codes = vectors("embedding",cache)
    lens = data["lengths"]
    clips = np.split(data["speech"], np.cumsum(lens)[:-1])
    gold = data["motion"].reshape(-1,16,6)
    truth = list(traces(gold,lens))
    valid = [(np.arange(1,n)>=2*FPS) & (np.arange(1,n)<n-2*FPS) for n in lens]
    scripted = [bool(re.search(r"_0_\d+_\d+$", name)) for name in data["recordings"]]
    voiced = [maximum_filter1d(x[:,0],13,mode="nearest")[1:] >= .35 for x in clips]
    masks = dict(all=[np.ones(n-1,bool) for n in lens], interior=valid,
                 speech_interior=[m & a for m,a in zip(valid,voiced)],
                 scripted_interior=[m & s for m,s in zip(valid,scripted)],
                 conversation_interior=[m & (not s) for m,s in zip(valid,scripted)])
    report = dict(protocol="Post-hoc sensitivity check on frozen checkpoints, no selection. "
                 "Interior drops the first and last two seconds. Speech additionally requires peak normalized "
                 "audio level >= 0.35 in a 13-bin neighborhood. Shifted F1 rolls the predicted mask by half "
                 "of the included intervals per recording. The unit gain diagnostic sets only the base "
                 "amplitude from 1.6 to 1.0, leaving activity and inferred embedding in place.",
                 scripted=sum(scripted), other=len(scripted)-sum(scripted), seeds={})
    for seed in SEEDS:
        models,cfg = load_separated(seed)
        prior = load(timing_folder(seed)/"embedding/best.pt")
        outputs = {name:[] for name in ("current","separated","unit_gain")}
        for x, code in zip(clips,codes):
            base, scores = branches(models,x)
            y = hold(base,scores,cfg["threshold"],cfg["alpha"])
            outputs["separated"].append(amplify(y,code,cfg))
            outputs["unit_gain"].append(amplify(y,code,dict(cfg,gain=1.)))
            outputs["current"].append(predict(*prior,x,code).reshape(-1,16,6))
        result = report["seeds"][str(seed)] = {}
        for name,seqs in outputs.items():
            track = np.concatenate(seqs)
            detected = list(traces(track,lens))
            result[name] = {k:totals(detected,truth,m) for k,m in masks.items()}
            if name == "unit_gain":
                ref = models[1]["ym"].numpy().reshape(16,6)
                result["unit_gain_metrics"] = _metrics(_measure(track,gold,ref,data,cache["labels"]))
            else:
                orig = json.loads((OUT/str(seed)/"test/summary.json").read_text())
                assert orig["models"][name]["summary"]["pooled"]["counts"] == result[name]["all"]["counts"]
    mean = report["average"] = {}
    for name in outputs:
        mean[name] = {}
        for mask in masks:
            mean[name][mask] = {k:float(np.mean([r[name][mask][k] for r in report["seeds"].values()]))
                                for k in ("pause_f1","pause_precision","pause_recall","shifted_pause_f1")}
    mean["unit_gain_metrics"] = {k:float(np.mean([r["unit_gain_metrics"][k] for r in report["seeds"].values()]))
                                 for k in result["unit_gain_metrics"]}
    (OUT/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(mean,indent=2))


if __name__ == "__main__":
    main()
