"""Check 24 held-out WAVs using the rotations actually generated in Unity."""
import argparse
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from limb_training.config import file_hash, PROJECT_ROOT
from limb_training.emotion_motion_eval import _wrists
from limb_training.evaluate_separated import _measure, _metrics
from limb_training.separated import OUT, branches, load_separated, synthesize, timing_folder
from limb_training.speech_metrics import FPS, SMOOTH_SECONDS
from limb_training.train_direct_speech import read_pairs
from limb_training.train_emotional_direct import conditions, load, matched, predict, vectors
from limb_training.unity_motion_eval import (differences, faded_prediction, manifest_text, panel,
                                              read_playback, source_quats)

HERE = OUT / "unity/panel"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = panel()
    path = HERE/"inputs.tsv"
    if args.prepare:
        HERE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(manifest_text(rows).encode("ascii"))
        return
    if path.read_text() != manifest_text(rows):
        raise ValueError("Unexpected panel membership")
    cache = conditions("test")
    data = matched(read_pairs("test"), cache)
    idx = [r["condition_index"] for r in rows]
    bounds = np.r_[0, np.cumsum(data["lengths"])]
    regions = [slice(bounds[i], bounds[i+1]) for i in idx]
    inputs = [data["speech"][s] for s in regions]
    targets = np.concatenate([data["motion"][s] for s in regions]).reshape(-1,16,6)
    labels = cache["labels"][idx]
    codes = vectors("embedding",cache)[idx]
    subset = {k: data[k][idx] for k in ("lengths","recordings","speakers")}
    if subset["recordings"].tolist() != [r["recording"] for r in rows]:
        raise ValueError("Wrong playback order")
    expected = [int(round(60*r["duration"])) for r in rows]
    if not np.array_equal(expected, 4*subset["lengths"]):
        raise ValueError("Expected full-length recordings")
    models, cfg = load_separated()
    current = load(timing_folder(2026)/"embedding/best.pt")
    old = [read_playback(HERE/f"{i}.bin",n)[1] for i,n in enumerate(expected)]
    new = [read_playback(HERE/f"{i}.separated.bin",n,1)[0] for i,n in enumerate(expected)]
    packed = PROJECT_ROOT/"unity/EmoAnimLab/Assets/Resources/paired_audio.bytes"
    with packed.open("rb") as stream:
        if stream.read(4) != b"DSP2":
            raise ValueError("Expected paired rig")
        stream.seek(16)
        ids = np.fromfile(stream, "<i4", 16)
        rest = source_quats(np.fromfile(stream, "<f4", 300).reshape(75,4)[ids])
    report = dict(manifest_sha256=file_hash(path), recordings=len(rows), seed=2026,
                  seconds=sum(expected)/60, frames_15hz=len(targets), models={}, parity={},
                  selection="First scripted test WAV per speaker and emotion in filename order. "
                            "Both generators used identical playback fades and frames 2, 6, 10, ...")
    details = {}
    ref = models[1]["ym"].numpy().reshape(16,6)
    for key, tracks in (("current",old), ("separated",new)):
        outputs = []
        for x, c in zip(inputs, codes):
            raw = (predict(*current,x,c).reshape(-1,16,6) if key=="current"
                   else synthesize(*branches(models,x),c,cfg))
            outputs.append(faded_prediction(x,raw,rest))
        actual = np.concatenate(tracks)
        error = differences(actual, np.concatenate(outputs))
        if error["max_deg"] > .05:
            raise ValueError(f"Parity failed for {key} {error}")
        scores = _measure(actual,targets,ref,subset,labels)
        details[key] = scores["per_recording"]
        report["models"][key] = _metrics(scores)
        report["parity"][key] = error
    report["wins"] = {metric:sum(b[metric]>a[metric] for a,b in zip(details["current"], details["separated"])
                              if None not in (a[metric],b[metric])) for metric in ("timing_corr","pause_f1")}
    k = next(i for i,r in enumerate(rows) if r["recording"] == "6/6_carla_0_81_81")
    report["sadness_38_to_40_s"] = {}
    motion = data["motion"][regions[k]]
    for label, array in (("recorded",motion), ("current",old[k]), ("separated",new[k])):
        xyz = _wrists(array,len(motion))
        trace = np.linalg.norm(np.diff(xyz,axis=0),axis=-1).mean(1) * FPS
        filtered = gaussian_filter1d(trace,SMOOTH_SECONDS * FPS)
        t = (np.arange(len(trace))+1)/FPS
        report["sadness_38_to_40_s"][label] = float(filtered[(t>=38) & (t<40)].mean())
    for key, result in (("summary",report),("per_recording",details)):
        (HERE/(key+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
