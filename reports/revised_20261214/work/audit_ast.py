"""Reproduce two legacy-model diagnostics without retraining or altering source data.

Run in the emo-anim environment:
    python -B reports/revised_20261214/work/audit_ast.py
Use --cache to specify an alternate v2 manifest directory. Manifest paths to
the original WAVs and cached motion tensors must be valid on this computer.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
from scipy.io import wavfile
import timm
import torch
from torch.nn import functional as F
import torchaudio

ROOT = Path(__file__).resolve().parents[3]
AST = ROOT / "audio_emotion_vector_extraction"
sys.path.insert(0, str(AST))
from ast_model import ASTEmotionExtractor

WEIGHTS = AST / "ast_emotion_extractor_weights.pth"
ANCHORS = AST / "master_emotion_anchors.json"


def digest(path):
    with path.open("rb") as handle:
        h = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(x):
    v = x.double().cpu().numpy()
    return dict(min=float(v.min()), median=float(np.median(v)), mean=float(v.mean()), max=float(v.max()))


def compare(solo, batch, anchors, labels, ids):
    cos = F.cosine_similarity(solo, batch)
    rel = (batch - solo).norm(dim=1) / solo.norm(dim=1)
    sa, ia = (F.normalize(solo) @ anchors.T).max(1)
    sb, ib = (F.normalize(batch) @ anchors.T).max(1)
    changed = [
        dict(index=i, recording_id=ids[i], solo=labels[int(ia[i])], solo_score=float(sa[i]),
             batch=labels[int(ib[i])], batch_score=float(sb[i]))
        for i in range(len(ids)) if ia[i] != ib[i]
    ]
    return dict(n=len(ids), cosine=describe(cos), relative_L2=describe(rel),
                changed=len(changed), changed_fraction=len(changed) / len(ids),
                changes=changed)


@torch.inference_mode()
def audit_embeddings(rows, device):
    # Suppress the redundant pretrained download. All parameters and buffers
    # are then restored strictly from the local trained checkpoint.
    create = timm.create_model
    with patch.object(timm, "create_model", lambda name, **kwargs: create(name, pretrained=False)):
        model = ASTEmotionExtractor()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    model.eval().to(device)
    raw = json.loads(ANCHORS.read_text(encoding="utf-8"))
    anchors = F.normalize(torch.tensor(list(raw.values()), device=device))
    ids, signals = [], []
    for row in rows:
        sr, signal = wavfile.read(row["audio_path"], mmap=True)
        assert (sr, signal.ndim, signal.dtype) == (16000, 1, np.int16) and len(signal) >= 160000
        signals.append(torch.from_numpy(signal[:160000].astype(np.float32)) / 32768)
        ids.append(row["recording_id"])
    audio = torch.stack(signals).to(device)
    batches = audio.split(8)
    solo = torch.cat([model(a[None, None]) for a in audio])
    ordinary = torch.cat([model(b[:, None]) for b in batches])
    repeat = torch.cat([model(a[None, None]) for a in audio[:5]])
    # Isolate normalization from the modified STFT in the export branch.
    def itemwise(b):
        mel = model.mel_transform(b[:, None])
        dim = (1, 2, 3)
        y = (mel - mel.mean(dim=dim, keepdim=True)) / (2 * mel.std(dim=dim, keepdim=True) + 1e-6)
        y = F.interpolate(y, (384, 384), mode="bilinear", align_corners=False)
        return model.emotion_head(model.v(y))

    control = torch.cat([itemwise(b) for b in batches])
    model.export_mode = True
    exported = torch.cat([model(b) for b in batches])
    return dict(
        scope="Same inputs, no label-based evaluation. Old checkpoint training membership unknown.",
        input="First 10 s of 16 kHz mono int16, scaled by 1/32768. Current validation manifest order.",
        scoring="Nearest stored class centroid by cosine similarity. Relative L2 = norm(batch-solo)/norm(solo).",
        parameters=sum(p.numel() for p in model.parameters()),
        labels=list(raw), recording_ids=ids, batch_sizes=[len(b) for b in batches],
        max_abs_repeat_error_first_five=float((solo[:5] - repeat).abs().max()),
        ordinary=compare(solo, ordinary, anchors, list(raw), ids),
        ordinary_with_itemwise_normalization=compare(solo, control, anchors, list(raw), ids),
        export_mode=compare(solo, exported, anchors, list(raw), ids),
    )


def audit_timing(rows):
    # Replay precisely the range stop and integer slicing conventions in
    # emotion_embedding/dataset_builder.py, without constructing the dataset.
    window, fps, sr = 128, 60.0, 16000
    width = int(window / fps * sr)
    full_pad = partial_pad = windows = 0
    rates = set()
    for row in rows:
        bvh = Path(row["motion_path"])
        cache = bvh.with_name(bvh.stem + "_cache.pt")
        motion = torch.load(cache, weights_only=True, map_location="meta")
        assert motion.shape[1] == row["frames"], cache
        rates.add(row["fps"])
        wav_rate, signal = wavfile.read(row["audio_path"], mmap=True)
        assert wav_rate == sr
        for start in range(0, motion.shape[1] - window, window):
            start_sample = int(start / fps * sr)
            windows += 1
            if start_sample >= len(signal):
                full_pad += 1
            elif start_sample + width > len(signal):
                partial_pad += 1
    return dict(
        scope="Post-hoc replay on current paired files and matching raw cache lengths. "
              "This is neither a historical count nor a claim about the newer resampled pipeline.",
        files=len(rows), cache_frame_counts_equal_raw=len(rows), raw_fps=sorted(rates),
        motion_frames=window, motion_seconds=[window / f for f in sorted(rates)],
        assumed_fps=fps, audio_samples=width, audio_seconds=width / sr,
        windows=windows, entirely_padded=full_pad, entirely_padded_fraction=full_pad / windows,
        partially_padded=partial_pad, unpadded=windows - full_pad - partial_pad,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("D:/Capstone_Project/emo_anim_cache/v2"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(2026)
    manifests = {name: args.cache / ("beat_" + name + ".jsonl") for name in ("train", "validation", "test")}
    splits = {s: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
              for s, p in manifests.items()}
    inputs = [*manifests.values(), AST / "ast_model.py", WEIGHTS, ANCHORS,
              ROOT / "emotion_embedding" / "dataset_builder.py"]
    result = dict(
        versions=dict(torch=torch.__version__, torchaudio=torchaudio.__version__, timm=timm.__version__,
                      scipy=scipy.__version__, numpy=np.__version__, device=args.device),
        sha256={p.name: digest(p) for p in inputs}, split_sizes={s: len(rows) for s, rows in splits.items()},
        batching=audit_embeddings(splits["validation"], args.device),
        timing=audit_timing([r for rows in splits.values() for r in rows]),
    )
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for key in ("ordinary", "ordinary_with_itemwise_normalization", "export_mode"):
        r = result["batching"][key]
        print(key, r["changed"], r["n"], r["relative_L2"]["median"], r["cosine"]["median"])
    print(result["timing"])
