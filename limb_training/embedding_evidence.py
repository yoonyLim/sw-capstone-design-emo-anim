"""Exploratory recording-level correlations for the fixed separated model."""
import json
import re
import numpy as np
import torch

from limb_training.separated import OUT
from limb_training.train_emotional_direct import conditions, vectors
from limb_training.config import file_hash


def strength(speed, spread_mm):
    # Same units, offsets and logarithms as train_separated.log_size.
    return .5 * (np.log(speed + .02) + np.log(spread_mm / 1000 + .01))


def estimates(x, y, groups, rng):
    # Equal weight per recording, fixed count per speaker. Re-center each draw.
    n = len(groups)
    samples = np.empty((5001,n),dtype=np.int32)
    slices, start = [], 0
    for speaker in np.unique(groups):
        ids = np.flatnonzero(groups==speaker)
        part = slice(start,start+len(ids))
        samples[0,part] = ids
        samples[1:,part] = rng.choice(ids,(5000,len(ids)))
        slices.append(part)
        start += len(ids)
    def residual(a):
        z = a[samples]
        for part in slices:
            z[:,part] -= z[:,part].mean(1,keepdims=True)
        return z / np.linalg.norm(z,axis=1,keepdims=True)
    target = residual(y)
    values = {k:(target*residual(v)).sum(axis=1) for k,v in x.items()}
    for baseline in ("off","previous","shuffled"):
        values["automatic_minus_"+baseline] = values["automatic"] - values[baseline]
    return {k:dict(estimate=float(v[0]), interval_95=np.percentile(v[1:],[2.5,97.5]).tolist())
            for k,v in values.items()}


def main():
    test = conditions("test")
    ids = test["recordings"]
    speakers = test["speakers"]
    labels = test["class_order"][test["labels"]]
    scripted = np.array([bool(re.search(r"_0_\d+_\d+$",name)) for name in ids])
    runs, weights = [], []
    for year in ("2026","2027"):
        folder = OUT/year
        provenance = json.loads((folder/"test/provenance.json").read_text())
        summary = json.loads((folder/"test/summary.json").read_text())
        assert provenance["model"] == file_hash(folder/"separated.pt")
        assert summary["details_sha256"] == file_hash(folder/"test/per_recording.json")
        rows = json.loads((folder/"test/per_recording.json").read_text())
        for arr in rows.values():
            assert [r["recording_id"] for r in arr] == ids.tolist()
            assert [r["emotion"] for r in arr] == labels.tolist()
        runs.append(rows)
        weights.append(torch.load(folder/"separated.pt",map_location="cpu",weights_only=True)["weights"].numpy())
    np.testing.assert_array_equal(*weights)
    def pair(mode, prefix=""):
        return np.array([[[r[prefix+k] for r in seed[mode]] for k in ("speed_m_s","spread_mm")] for seed in runs])
    truth = pair("current","true_")
    np.testing.assert_array_equal(*truth)
    recorded = strength(*truth[0])
    models = dict(automatic="separated", off="activity", previous="current", shuffled="shuffled")
    stats = {k:pair(m) for k,m in models.items()}
    predictions = {k:strength(*a.mean(0)) for k,a in stats.items()}
    predictions["embedding_log_gain"] = np.clip(vectors("embedding",test)@weights[0],-.35,.35).astype(float)
    rng = np.random.default_rng(2026)
    result = dict(protocol="Exploratory Pearson correlation across recordings after subtracting each speaker's "
                  "mean within each subset. Intensity uses 0.5*(log(mean speed in m/s + 0.02) + "
                  "log(RMS wrist spread in m + 0.01)). Generated speed and spread averaged across the two "
                  "runs per clip. The log gain is the clipped projection of the 64D embedding. Off keeps the "
                  "activity filter and fixed base gain. Shuffled uses one within-speaker permutation. "
                  "Percentile intervals from 5000 paired recording draws within speakers, conditional on "
                  "the three speakers and fitted models. No test refit or human emotion recognition test.")
    for name,mask in (("all",np.ones(len(ids),bool)),("scripted",scripted)):
        result[name] = dict(n=int(mask.sum()),correlations=estimates({k:x[mask] for k,x in predictions.items()},
                            recorded[mask],speakers[mask],rng))
    result["scripted_speed_delta_m_s"] = {}
    for label in ("sadness","happiness"):
        contrast = {}
        for k,v in dict(recorded=truth, **stats).items():
            per_speaker = {}
            for s in np.unique(speakers):
                select = scripted & (speakers==s)
                per_speaker[str(s)] = (v[:,0,select & (labels==label)].mean(1) -
                                       v[:,0,select & (labels=="neutral")].mean(1)).tolist()
            contrast[k] = dict(mean=float(np.mean(list(per_speaker.values()))), by_speaker_and_seed=per_speaker)
        result["scripted_speed_delta_m_s"][label] = contrast
    path = OUT/"embedding_evidence.json"
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for sample in ("all","scripted"):
        print(sample,{k:np.round([v["estimate"],*v["interval_95"]],4).tolist() for k,v in result[sample]["correlations"].items()})
    for label,c in result["scripted_speed_delta_m_s"].items():
        print(label,{k:round(m["mean"],5) for k,m in c.items()})


if __name__ == "__main__":
    main()
