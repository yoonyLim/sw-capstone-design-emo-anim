"""Replace only the embedding on fixed speech and measure independent endpoint responses."""
import json
import numpy as np
import torch

from limb_training.eval_limb_specific import SEEDS, SWAPS
from limb_training.limb_specific import ROOT, activity, apply_filter, audio_codes, condition, decode, load
from limb_training.part_targets import describe, ENDPOINTS
from limb_training.train_direct_speech import read_pairs
from limb_training.train_emotional_direct import conditions, matched, vectors


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    train = conditions("train")
    codes = vectors("embedding",train)
    means = np.stack([codes[train["labels"]==list(train["class_order"]).index(name)].mean(0) for name in SWAPS])
    cache = conditions("test")
    data = matched(read_pairs("test"),cache)
    report = dict(protocol="Training mean codes on identical speech. Mean signed changes from Neutral in m/s, "
                           "mm and log intensity. The root is fixed. RightHand and LeftHand are the wrist markers.",
                  recordings=len(cache["recordings"]),runs={})
    for seed in SEEDS:
        net, ck, previous, cfg, params = load(seed)
        archive = json.loads((ROOT/str(seed)/"test/summary.json").read_text())
        tracks = []
        for x in np.split(data["speech"], np.cumsum(data["lengths"])[:-1]):
            raw = decode(net,condition(audio_codes(net,ck,x),means,params),full=True)
            scores = activity(previous,x)
            tracks.append([describe(apply_filter(y,scores,cfg)) for y in raw])
        values = {k:np.array([[v[k] for v in row] for row in tracks]) for k in tracks[0][0]}
        np.savez(ROOT/str(seed)/"test/swaps.npz", classes=SWAPS, endpoints=ENDPOINTS,
                 recordings=cache["recordings"], **values)
        rows = report["runs"][seed] = {}
        for i,name in enumerate(SWAPS):
            if name=="neutral":
                continue
            delta = {k:v[:,i]-v[:,SWAPS.index("neutral")] for k,v in values.items()}
            speed = delta["speed"]
            np.testing.assert_allclose(speed[:,1:3].mean(),
                archive["same_audio"]["pairs"][name+"_minus_neutral"]["speed_delta_m_s"],atol=1e-6)
            item = rows[name] = {}
            for j,tip in enumerate(ENDPOINTS):
                item[tip] = {k:float(v[:,j].mean()) for k,v in delta.items()}
                item[tip]["faster"] = int(np.sum(speed[:,j]>0))
            item["opposite_speed_changes_at_wrists"] = int(np.sum(speed[:,1]*speed[:,2]<0))
            print(seed,name,"m/s",speed.mean(0).round(5),"opposite",item["opposite_speed_changes_at_wrists"],flush=True)
    (ROOT/"swaps.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
