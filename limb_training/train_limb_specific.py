"""Learn local latent scale/shift functions through the frozen motion decoder.

Per-recording targets use whole clips. During fitting we estimate generated
statistics on four fixed, non-overlapping four-second excerpts per recording.
"""
import argparse
import json
import time

import numpy as np
from scipy.special import expit
import torch
from torch import nn

from limb_training.config import file_hash
from limb_training.geometry import rotation_6d_to_matrix, forward_kinematics
from limb_training.limb_specific import BODY, ROOT, VERSION, activity, audio_codes, backbone
from limb_training.part_targets import LOCAL, OFFSETS, PARENTS, SKELETON, TIPS
from limb_training.speech_pairs import FPS
from limb_training.train_direct_speech import read_pairs, smooth
from limb_training.train_emotional_direct import DEFAULT_DIR, conditions, matched, vectors

CLIPS, SIZE, MARGIN = 4, 60, 8
WINDOW = SIZE + 2*MARGIN


def target_data(split, cache):
    with np.load(ROOT/"targets"/(split+".npz")) as source:
        if (list(source["parts"]) != list(BODY) or str(source["split"])!=split
                or str(source["skeleton_sha256"])!=file_hash(SKELETON)
                or str(source["condition_sha256"])!=file_hash(DEFAULT_DIR/(split+".npz"))
                or any(not np.array_equal(cache[k], source[k]) for k in ("recordings","speakers","starts","stops"))):
            raise ValueError("Misaligned endpoint targets")
        return source["strength"].astype(np.float32)


def excerpt_indices(n):
    if n < SIZE:
        raise ValueError("Expected a complete gesture window")
    starts = np.floor((np.arange(CLIPS)+.5)*n/CLIPS - SIZE/2).astype(int)
    return (starts[:,None]+np.arange(-MARGIN,SIZE+MARGIN)).clip(0,n-1)


def center(x, speaker_indices):
    return x - (speaker_indices @ x)


def speaker_matrix(ids):
    same = (np.asarray(ids)[:,None] == np.asarray(ids)[None,:])
    return (same / same.sum(1,keepdims=True)).astype(np.float32)


def response_matrix(logits, cfg):
    # Linear map equivalent to the bidirectional per-frame update on each crop.
    a = cfg["alpha"]*(.01+.99*expit(6*(logits-cfg["threshold"])))
    n = a.shape[-1]
    eye = np.eye(n,dtype=np.float32)
    forward = np.zeros((*a.shape,n),dtype=np.float32)
    forward[...,0,:] = eye[0]
    for t in range(1,n):
        forward[...,t,:] = (1-a[...,t,None])*forward[...,t-1,:] + a[...,t,None]*eye[t]
    backward = np.broadcast_to(eye[-1], forward[...,0,:].shape)
    forward[...,-1,:] += backward
    for t in range(n-2,-1,-1):
        backward = (1-a[...,t+1,None])*backward + a[...,t+1,None]*eye[t]
        forward[...,t,:] += backward
    return forward*.5


@torch.no_grad()
def prepare(split, bundle, device):
    net, ck, previous, control = bundle
    cache = conditions(split)
    data = matched(read_pairs(split), cache)
    if ck["settings"][split+"_manifest"] != str(data["manifest"]):
        raise ValueError("Motion split changed")
    y = target_data(split,cache)
    z, means, logit = [],[],[]
    for x in np.split(data["speech"], np.cumsum(data["lengths"])[:-1]):
        features = audio_codes(net,ck,x)[0]
        idx = excerpt_indices(len(x))
        z.append(features[:,idx].permute(1,0,2).contiguous())
        means.append(features[32:].mean(1))
        logit.append(activity(previous,x)[idx])
    ids = cache["speakers"]
    speakers = np.unique(ids)
    matrix = speaker_matrix(ids)
    target = y-matrix@y
    # A within-speaker target neutralizes individual resting pose and scale.
    # Equal speaker influence, with counts floored for the sparsest speakers.
    count = (ids[:,None]==ids[None,:]).sum(1)
    weight = 1/np.maximum(count,10)
    weight = weight/weight.mean()
    tracks = dict(z=torch.stack(z), means=torch.stack(means),
                  filters=torch.from_numpy(response_matrix(np.stack(logit),control)),
                  e=torch.from_numpy(vectors("embedding",cache)), target=torch.from_numpy(target),
                  weight=torch.as_tensor(weight,dtype=torch.float32))
    print("Prepared",split,len(y),"recordings",len(speakers),"speakers, minimum frames",min(data["lengths"]),flush=True)
    return {k:v.to(device) for k,v in tracks.items()},torch.from_numpy(matrix).to(device)


class LocalAffine(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(160,64))
        self.shift = nn.Parameter(torch.zeros(160,64))

    def forward(self,z,means,e):
        log_gain = (e @ self.scale.T).clamp(-.45,.45)
        shift = (e @ self.shift.T).clamp(-.30,.30)
        delta = (z[:,:,32:]-means[:,None,:,None]) * log_gain.expm1()[:,None,:,None]
        local = z[:,:,32:] + delta + shift[:,None,:,None]
        return torch.cat([z[:,:,:32],local],dim=2), log_gain, shift


class Endpoints(nn.Module):
    """Only ancestral joints are needed for the five positions."""
    def __init__(self,net, gain):
        super().__init__()
        self.net = net
        self.gain = gain
        self.register_buffer("offsets",OFFSETS.float())
        self.register_buffer("rows",net.order[LOCAL].clone())

    def forward(self,z,filters):
        batch = len(z)
        z = z.flatten(0,1)
        joint = self.net.decode(z,full_body=True)[:,:,LOCAL]
        x = rotation_6d_to_matrix(joint)[...,:2,:].flatten(2)
        x = smooth(x.transpose(1,2)).transpose(1,2)
        filtered = torch.bmm(filters.flatten(0,1),x)[:,MARGIN:-MARGIN]
        filtered = filtered.reshape(batch,CLIPS*SIZE,-1)
        avg = filtered.mean(1,keepdim=True)
        scaled = avg+self.gain*(filtered-avg)
        rotation = rotation_6d_to_matrix(scaled.reshape(batch,-1,len(LOCAL),6))
        identity = torch.eye(3,device=z.device).expand(batch,CLIPS*SIZE,1,3,3)
        xyz = forward_kinematics(torch.cat([identity,rotation],2),self.offsets,PARENTS)[:,:,TIPS]
        speed = xyz.view(batch,CLIPS,SIZE,5,3).diff(dim=2).norm(dim=-1).mean((1,2))*FPS
        spread = xyz.var(dim=1,correction=0).sum(-1).clamp_min(1.e-12).sqrt()
        return .5*((speed+.02).log()+(spread+.01).log())


def prescore(endpoint,data,head=None):
    values = []
    for i in range(0,len(data["z"]),32):
        sl = slice(i,i+32)
        z=data["z"][sl]
        if head is not None:
            z=head(z,data["means"][sl],data["e"][sl])[0]
        values.append(endpoint(z,data["filters"][sl]))
    return torch.cat(values)


def objective(residual):
    # Keep the two wrist measurements and their difference explicit.
    asymmetry = residual[:,2] - residual[:,1]
    return (residual.square()*residual.new_tensor([.15,.30,.30,.125,.125])).sum(1) + .12*asymmetry.square()


@torch.no_grad()
def validate(endpoint, data, matrix, head):
    value = center(prescore(endpoint,data,head),matrix)
    target = data["target"]
    error = (objective(value-target)*data["weight"]).mean()
    corr = nn.functional.cosine_similarity(value,target,dim=0)
    return dict(loss=float(error),correlations=corr.tolist())


def train(seed,epochs=16):
    start = time.perf_counter()
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = ROOT/str(seed)
    if (folder/"limb.pt").exists():
        raise FileExistsError("Keep the selected model frozen")
    bundle = backbone(seed)
    train_data,tm = prepare("train",bundle,device)
    val_data,vm = prepare("validation",bundle,device)
    cfg = bundle[-1]
    endpoint = Endpoints(bundle[0],cfg["gain"]).to(device).eval().requires_grad_(False)
    head = LocalAffine().to(device)
    opt = torch.optim.AdamW(head.parameters(),lr=.009,weight_decay=.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.001)
    history, best = [],float("inf")
    base = validate(endpoint,val_data,vm,None)
    print(seed,"off",base,flush=True)
    for epoch in range(1,epochs+1):
        with torch.no_grad():
            # Re-estimate generated speaker means once per epoch, using only training clips.
            mean = tm @ prescore(endpoint,train_data,head)
        for ids in torch.randperm(len(mean),device=device).split(32):
            z,s,b = head(train_data["z"][ids],train_data["means"][ids],train_data["e"][ids])
            value = endpoint(z,train_data["filters"][ids])
            residual = value - mean[ids] - train_data["target"][ids]
            loss = (objective(residual)*train_data["weight"][ids]).mean() + .025*s.square().mean()+.06*b.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sched.step()
        metrics = validate(endpoint,val_data,vm,head)
        metrics.update(epoch=epoch,elapsed=time.perf_counter()-start)
        print(seed,epoch,"validation loss",round(metrics["loss"],6),"corr",np.round(metrics["correlations"],3),flush=True)
        history.append(metrics)
        if metrics["loss"] < best:
            best=metrics["loss"]
            selected = dict(version=VERSION,seed=seed,body=BODY,latent_sha256=file_hash(folder/"latent/best.pt"),
                            source_hashes=cfg["sources"],gain=cfg["gain"],validation=metrics,
                            target_hashes={k:file_hash(ROOT/"targets"/(k+".npz")) for k in ("train","validation")},
                            **{k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
        (folder/"validation.json").write_text(json.dumps(dict(off=base,history=history,selected=selected["validation"]),indent=2))
    torch.save(selected,folder/"limb.tmp")
    (folder/"limb.tmp").replace(folder/"limb.pt")
    print("Selected",seed,selected["validation"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[2026,2027])
    args=parser.parse_args()
    for s in args.seeds:
        train(s)
