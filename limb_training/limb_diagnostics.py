"""Evaluate all five endpoints, arm preference and per-part isolation of the frozen models."""
import json

import numpy as np
import torch

from limb_training.embedding_evidence import strength
from limb_training.eval_limb_specific import MODELS, SEEDS, _interval, SEED, RESAMPLES
from limb_training.export_direct_speech import DEMO
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.limb_specific import BODY, ROOT, audio_codes, condition, decode, load, apply_filter, activity
from limb_training.part_targets import ENDPOINTS
from limb_training.train_limb_specific import target_data
from limb_training.train_emotional_direct import conditions

VARIANTS = ("limb","off","global","shuffled")


def preference(left, right, speakers, truth=None):
    if (left == right).any():
        raise ValueError("Tied wrist intensities require a tie rule")
    chosen = left > right
    result = dict(n=len(chosen), left=int(chosen.sum()), right=int((~chosen).sum()),
                  left_fraction=float(chosen.mean()), by_speaker={})
    for s in np.unique(speakers):
        rows = chosen[speakers == s]
        result["by_speaker"][str(s)] = dict(n=len(rows), left=int(rows.sum()))
    if truth is not None:
        result.update(correct=int((truth==chosen).sum()), accuracy=float((truth==chosen).mean()))
    return result


def correlations(y, signals, groups):
    rng = np.random.default_rng(SEED)
    indices, cuts, start = [], [], 0
    for person in np.unique(groups):
        ix = np.flatnonzero(groups==person)
        indices.append(np.vstack((ix, rng.choice(ix, (RESAMPLES,len(ix))))))
        cuts.append(slice(start,start+len(ix)))
        start += len(ix)
    take = np.hstack(indices)
    def normalized(v):
        a = v[take].astype(np.float64)
        for cut in cuts:
            a[:,cut] -= a[:,cut].mean(1,keepdims=True)
        return a / np.linalg.norm(a,axis=1,keepdims=True)
    ref = normalized(y)
    values = {k:(normalized(v)*ref).sum(1) for k,v in signals.items()}
    for k in VARIANTS[1:]:
        values["limb_minus_"+k] = values["limb"]-values[k]
    return {k:dict(estimate=float(x[0]), **_interval(x[1:])) for k,x in values.items()}


@torch.inference_mode()
def isolation(seed):
    from scipy.io import wavfile
    from limb_training.emotion_inputs import encode_wav
    from limb_training.speech_features import speech_features
    from limb_training.train_audio_condition import as_float
    net, ck, old, control, weights = load(seed)
    rate, samples = wavfile.read(DEMO)
    x = speech_features(as_float(samples),rate)
    a = activity(old,x)
    z = audio_codes(net,ck,x)
    e = encode_wav(DEMO)/np.float32(8)
    def rotations(latent):
        pred = apply_filter(decode(net,latent,True)[0],a,control)
        return rotation_6d_to_matrix(torch.tensor(pred,dtype=torch.float64)).numpy()
    ref = rotations(z)
    result = {}
    for i,name in enumerate(BODY):
        changed = condition(z,e,weights,np.arange(len(BODY))==i)
        if not torch.equal(changed[:,:32], z[:,:32]):
            raise ValueError("Modified shared code")
        matrices = rotations(changed)
        inside = np.isin(np.arange(75),ck["settings"]["parts"][name]["output_indices"])
        if not np.array_equal(matrices[:,~inside],ref[:,~inside]):
            raise ValueError("Cross-part leakage in local rotations")
        trace = (matrices[:,inside]*ref[:,inside]).sum((-1,-2))
        degrees = np.degrees(np.arccos(np.clip((trace-1)*.5,-1,1)))
        if not np.isfinite(degrees).all() or degrees.max()<1.e-4:
            raise ValueError("Inactive part")
        result[name] = dict(max_local_deg=float(degrees.max()),mean_local_deg=float(degrees.mean()),
                            other_local_rotations_unchanged=True)
    return result


def main():
    torch.set_num_threads(4)
    summary = dict(protocol="Identity root. Means over two seeds precede log intensity. Correlations remove "
                   "speaker means. Paired recording resamples within speakers. Local joint isolation is "
                   "checked on the demo WAV before forward kinematics. Single-gain control uses the latent backbone.",
                   splits={}, models={}, endpoints={}, isolation={})
    for split in ("train","validation","test"):
        cache = conditions(split)
        target_data(split,cache)
        with np.load(ROOT/"targets"/(split+".npz")) as t:
            y = t["strength"]
            speakers = t["speakers"]
            summary["splits"][split] = preference(y[:,2],y[:,1],speakers)
    actual = y[:,2]>y[:,1]
    stats, details = [], []
    for seed in SEEDS:
        directory = ROOT/str(seed)/"test"
        summary["isolation"][seed] = isolation(seed)
        with np.load(directory/"endpoints.npz") as data:
            for key in ("recordings","speakers"):
                np.testing.assert_array_equal(data[key],cache[key])
            stats.append(dict(data))
        details.append(json.loads((directory/"per_recording.json").read_text()))
    signals = {}
    for k in MODELS:
        arms = []
        for side in ("right","left"):
            speed,spread = [np.mean([[r[side+field] for r in run[k]] for run in details],axis=0)
                            for field in ("_speed_m_s","_spread_mm")]
            arms.append(strength(speed,spread))
        summary["models"][k] = preference(arms[1],arms[0],speakers,actual)
        if k in VARIANTS:
            signals[k] = strength(*(np.mean([run[k+suffix] for run in stats],axis=0)
                                    for suffix in ("_speed","_spread_mm")))
            np.testing.assert_allclose(signals[k][:,1:3],np.stack(arms,axis=1),atol=1.e-8)
    for i,name in enumerate(ENDPOINTS):
        summary["endpoints"][name] = correlations(y[:,i], {k:x[:,i] for k,x in signals.items()}, speakers)
        print(name,{k:round(v["estimate"],4) for k,v in summary["endpoints"][name].items()})
    (ROOT/"diagnostics.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
