"""Audio-only, per-part modulation of the existing frozen five-part motion decoder."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d
from scipy.special import expit
import torch

from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.geometry import rotation_6d_to_matrix
from limb_training.separated import _bidirectional, load_separated
from limb_training.speech_latents import PARTS, WIDTH, AUTOENCODER
from limb_training.speech_pairs import JOINTS
from limb_training.train_direct_speech import smooth
from limb_training.train_latent_speech import load as load_latent

ROOT = PROJECT_ROOT / "runs/limb_specific"
VERSION = "part_affine_v1"
BODY = PARTS[1:]


def backbone(seed):
    directory = ROOT / str(seed) / "latent"
    path = directory / "best.pt"
    net, ck = load_latent(path)
    history = json.loads((directory / "history.json").read_text())
    previous, control = load_separated(seed)
    cfg = ck["settings"]
    if (len(history) != cfg["epochs"] or cfg["seed"] != seed or ck["validation"] != max(history, key=lambda r:r["score"])
            or cfg["autoencoder"] != file_hash(AUTOENCODER) or
            any(cfg[k] != previous[1]["settings"][k] for k in
                ("train_manifest","validation_manifest","condition_hashes","train_speakers","joints","fps"))):
        raise ValueError("Incompatible latent backbone, split or Autoencoder")
    return net.requires_grad_(False), ck, previous, control


def load(seed=2026):
    net, ck, previous, control = backbone(seed)
    path = ROOT/str(seed)
    settings = torch.load(path/"limb.pt", weights_only=True, map_location="cpu")
    if (settings["version"] != VERSION or settings["seed"] != seed or settings["body"] != BODY
            or settings["latent_sha256"] != file_hash(path/"latent/best.pt")
            or settings["source_hashes"] != control["sources"]
            or settings["gain"] != control["gain"]
            or any(settings[k].shape != (160,64) or not torch.isfinite(settings[k]).all()
                   for k in ("scale","shift"))):
        raise ValueError("Invalid or mismatched per-part model")
    return net, ck, previous, control, settings


@torch.inference_mode()
def audio_codes(net, ck, x):
    if x.ndim != 2 or x.shape[1] != 12 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite 15 Hz speech feature sequence")
    return net.audio(((torch.as_tensor(x, dtype=torch.float32)-ck["xm"])/ck["xs"]).T[None])


def condition(z, code, params, enabled=None):
    """Apply one learned scale and offset per local channel. Shared context bypasses the transform."""
    e = torch.as_tensor(code, dtype=z.dtype, device=z.device).reshape(-1,64)
    if (z.ndim!=3 or z.shape[1]!=192 or z.shape[-1]<1 or len(z) not in (1,len(e))
            or not torch.isfinite(e).all()):
        raise ValueError("Unexpected latent or embedding dimensions")
    scales = (e @ params["scale"].T).clamp(-.45,.45).exp()
    shifts = (e @ params["shift"].T).clamp(-.3,.3)
    shared, local = z[:,:WIDTH], z[:,WIDTH:]
    center = local.mean(dim=-1,keepdim=True)
    # Residual form makes zero-code bypass exact.
    result = local + (scales[...,None]-1)*(local-center) + shifts[...,None]
    if enabled is not None:
        mask = torch.as_tensor(enabled,device=z.device,dtype=torch.bool)
        if mask.shape != (len(BODY),):
            raise ValueError("One switch per body part required")
        result = torch.where(mask.repeat_interleave(WIDTH)[None,:,None], result, local)
    return torch.cat([shared.expand(len(e),-1,-1), result], dim=1)


@torch.inference_mode()
def decode(net, z, full=False):
    raw = net.decode(z, full_body=True)
    if not full:
        raw = raw[:,:,JOINTS]
    out = rotation_6d_to_matrix(raw)[...,:2,:].flatten(2)
    return smooth(out.transpose(1,2)).transpose(1,2).contiguous().cpu().numpy()


def apply_filter(poses, logits, cfg, gain=None):
    # Same learned activity coefficients and gain as the previous separated model.
    if poses.ndim!=2 or poses.shape[1] not in (96,450) or len(poses)!=len(logits) or not len(poses):
        raise ValueError("Invalid recording")
    gate = expit(6 * (logits-cfg["threshold"]))
    updates = (cfg["alpha"] * (.01 + .99 * gate)).astype(np.float32)
    filtered = _bidirectional(np.ascontiguousarray(poses, dtype=np.float32), updates)
    mean = filtered.mean(0,dtype=np.float64).astype(np.float32)
    gain = cfg["gain"] if gain is None else gain
    result = (mean + np.float32(gain)*(filtered-mean)).reshape(len(poses),-1,6)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite limb prediction")
    return result


@torch.inference_mode()
def activity(previous, x):
    _, _, head, ac = previous
    data = (torch.as_tensor(x,dtype=torch.float32) - ac["xm"])/ac["xs"]
    return convolve1d(head(data.T[None])[0,0].numpy(),np.array([1,4,6,4,1])/16.,mode="nearest")


def predict(models, x, vector, full=False, enabled=None):
    net, ck, previous, control, params = models
    z = condition(audio_codes(net,ck,x),vector,params,enabled)
    if len(z)!=1:
        raise ValueError("Use one recording vector")
    return apply_filter(decode(net,z,full)[0],activity(previous,x),control)


def generate(wav, seed=2026, full=False):
    from scipy.io import wavfile
    from limb_training.emotion_inputs import encode_wav
    from limb_training.speech_features import speech_features
    from limb_training.train_audio_condition import as_float
    rate, samples = wavfile.read(wav)
    return predict(load(seed),speech_features(as_float(samples),rate),encode_wav(wav)/np.float32(8),full)


if __name__ == "__main__":
    from limb_training.generate_emotional_direct import save_bvh
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,choices=(2026,2027),default=2026)
    parser.add_argument("--full-body", action="store_true", help="Write all non-root BVH rotations, including experimental legs and fingers")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() not in (".bvh",".npz"):
        parser.error("Use a fresh .bvh (matched rig) or .npz (all decoder outputs) file")
    torch.set_num_threads(4)
    if args.output.suffix.lower()==".bvh":
        if args.full_body:
            save_bvh(generate(args.wav,args.seed,True)[:,1:], args.output, list(range(1,75)))
        else:
            save_bvh(generate(args.wav,args.seed),args.output)
    else:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        np.savez(args.output,rotations_6d=generate(args.wav,args.seed,True),fps=15,parts=BODY)
    print("Verified",args.output)
