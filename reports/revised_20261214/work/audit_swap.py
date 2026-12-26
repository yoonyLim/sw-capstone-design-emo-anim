"""Reproduce the legacy emotion slider comparison without training or writing BVHs.

Run in the emo-anim environment with the original BEAT motion paths available:
    python -B reports/revised_20261214/work/audit_swap.py
"""
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
LEGACY = ROOT / "emotion_embedding"
sys.path[:0] = [str(LEGACY), str(ROOT)]
import inference as cli
from limb_training.config import file_hash, read_jsonl

MANIFEST = ROOT / "manifests/emotion_audit/emotion_ready/beat_validation.jsonl"
FRAMES = 128
CONDITIONS = ("Neutral", "Happiness", "Sadness")


def load_window(row):
    """Read the same rotation columns as BVHMotionParser, skipping unneeded frames."""
    start = (row["frames"] - FRAMES) // 2
    if start < 0:
        raise ValueError(row["recording_id"])
    with open(row["motion_path"], encoding="ascii") as handle:
        skeleton = []
        for line in handle:
            stripped = line.strip()
            if stripped == "MOTION":
                break
            if stripped and not stripped.startswith("OFFSET"):
                skeleton.append(stripped)
        if int(next(handle).split(":")[1]) != row["frames"]:
            raise ValueError("BVH frame count mismatch")
        if not np.isclose(1 / float(next(handle).split(":")[1]), row["fps"]):
            raise ValueError("BVH cadence mismatch")
        data = np.loadtxt(islice(handle, start, start + FRAMES), dtype=np.float64)
    if data.shape != (FRAMES, 3 + 3 * 75) or not np.isfinite(data).all():
        raise ValueError("Invalid BVH frame data")
    values = torch.from_numpy(data[:, 3:].reshape(FRAMES, 75, 3)).float().permute(2, 0, 1)
    return start, skeleton, values.unsqueeze(0)


def parts(joints):
    torso = ["Spine", "Spine1", "Spine2", "Spine3", "Neck", "Neck1", "Head", "HeadEnd"]
    arms = [s + j for s in ("Left", "Right") for j in ("Shoulder", "Arm", "ForeArm", "Hand")]
    legs = [s + j for s in ("Left", "Right") for j in
            ("UpLeg", "Leg", "Foot", "ForeFoot", "ToeBase", "ToeBaseEnd")]
    frozen = [j for j in joints if j == "Hips" or cli.is_finger_joint(j)]
    if sorted(torso + arms + legs + frozen) != sorted(joints) or joints[0] != "Hips":
        raise ValueError("Unexpected skeleton or anchor mask")
    return dict(all_free=torso + arms + legs, spine_neck_head=torso, arms=arms, legs=legs, copied=frozen)


def wrap(x):
    return (x + 180) % 360 - 180


def cosine(a, b):
    x, y = a.reshape(-1).double(), b.reshape(-1).double()
    return (x @ y / (x.norm() * y.norm())).item()


def measure(motions, indices):
    source, n, h, s = [m[0, :, :, indices].double() for m in motions]
    hn, sn, hs = wrap(h - n), wrap(s - n), wrap(h - s)
    speed = lambda m: wrap(m.diff(dim=1)).abs().mean().item()
    return dict(
        happiness_vs_neutral_deg=hn.abs().mean().item(),
        sadness_vs_neutral_deg=sn.abs().mean().item(),
        happiness_vs_sadness_deg=hs.abs().mean().item(),
        neutral_vs_source_deg=wrap(n - source).abs().mean().item(),
        delta_cosine=cosine(hn, sn),
        source_speed_deg_per_frame=speed(source),
        neutral_speed_deg_per_frame=speed(n),
        happiness_speed_deg_per_frame=speed(h),
        sadness_speed_deg_per_frame=speed(s),
    )


def summarize(records):
    summary = {}
    for part in records[0]["measurements"]:
        rows = [r["measurements"][part] for r in records]
        def describe(key):
            v = np.array([r[key] for r in rows])
            return dict(mean=float(v.mean()), median=float(np.median(v)), min=float(v.min()), max=float(v.max()))
        counts = {}
        for lhs, rhs in (("happiness", "neutral"), ("sadness", "neutral"), ("happiness", "sadness")):
            counts[f"{lhs}_faster_than_{rhs}"] = sum(
                r[f"{lhs}_speed_deg_per_frame"] > r[f"{rhs}_speed_deg_per_frame"] for r in rows
            )
        counts["positive_delta_cosine"] = sum(r["delta_cosine"] > 0 for r in rows)
        counts["happiness_delta_larger_than_sadness"] = sum(
            r["happiness_vs_neutral_deg"] > r["sadness_vs_neutral_deg"] for r in rows)
        counts["neutral_source_gap_larger_than_both_slider_changes"] = sum(
            r["neutral_vs_source_deg"] > max(r["happiness_vs_neutral_deg"], r["sadness_vs_neutral_deg"])
            for r in rows)
        summary[part] = dict(**{k: describe(k) for k in rows[0]}, counts=counts)
    return dict(n=len(records), **summary)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    with patch.object(sys, "argv", ["inference.py", "--emotion-source", "sliders"]):
        defaults = cli.parse_args()
    if (defaults.no_root_anchor or defaults.no_finger_anchor or defaults.style_multiplier != 1
            or Path(defaults.anchors).name != "master_emotion_anchors_raw.json"):
        raise ValueError("Legacy slider defaults changed")
    anchors = cli.load_emotion_anchors(defaults.anchors, "cpu")
    conditions = [cli.build_slider_emotion_vector(anchors, {} if k == "Neutral" else {k: 1.0})
                  for k in CONDITIONS]
    for name, vector in zip(CONDITIONS, conditions):
        torch.testing.assert_close(vector, anchors[name])
    rows = read_jsonl(MANIFEST)
    if len(rows) != 61 or len({r["recording_id"] for r in rows}) != 61 or any(r["mirrored"] for r in rows):
        raise ValueError("Expected the 61 distinct, unmirrored validation recordings")
    reference = cli.BVHMotionParser(Path(rows[0]["motion_path"]).as_posix())
    graph = reference.get_adjacency_matrix()
    groups = parts(reference.joints)
    ids = {k: [reference.joints.index(j) for j in v] for k, v in groups.items()}
    stats = torch.load(defaults.motion_stats, map_location="cpu", weights_only=True)
    mean, std = stats["mean"], stats["std"]
    encoder, generator = cli.load_motion_models("cpu", len(reference.joints), defaults.content_weights,
                                                defaults.generator_weights)
    records = []
    digest = hashlib.sha256()
    max_repeat_error = 0.
    for i, row in enumerate(rows):
        start, hierarchy, source = load_window(row)
        if i == 0:
            reference_hierarchy = hierarchy
            torch.testing.assert_close(source[0], reference.get_motion_tensor()[:, start:start+FRAMES], atol=0, rtol=0)
        if hierarchy != reference_hierarchy:
            raise ValueError("Skeleton or channel order differs")
        digest.update(source.contiguous().numpy().astype("<f4", copy=False).tobytes())
        code = encoder((source - mean) / std, graph)
        outputs = []
        for vector in conditions + conditions[:1]:
            generated = generator(code, vector, graph, style_multiplier=defaults.style_multiplier) * std + mean
            cli.anchor_generated_channels(generated, source, reference.joints, True, True)
            if not torch.equal(generated[..., ids["copied"]], source[..., ids["copied"]]):
                raise ValueError("Root/finger copying failed")
            outputs.append(generated)
        repeat = outputs.pop()
        max_repeat_error = max(max_repeat_error, float((outputs[0] - repeat).abs().max()))
        measurements = {k: measure([source, *outputs], indices) for k, indices in ids.items() if k != "copied"}
        records.append(dict(recording_id=row["recording_id"], source_label=row["emotion"],
                            start_frame_zero_based=start, measurements=measurements))
        if (i+1) % 10 == 0:
            print(f"Processed {i+1}/{len(rows)}", flush=True)
    files = [MANIFEST, Path(defaults.content_weights), Path(defaults.generator_weights), Path(defaults.anchors),
             Path(defaults.motion_stats), *[LEGACY / f"{k}.py" for k in (
                 "inference", "motion_generator", "motion_model", "content_encoder", "bvh_loader")]]
    result = dict(
        scope="Post-hoc controlled slider response on the current validation manifest. Membership in "
              "legacy training is unknown. No audio extraction, retraining or perceptual evaluation.",
        inputs="One centered 128-frame window per raw BVH. One content code per window, unit slider "
               "for each target separately, no sliders for Neutral. The source label may vary.",
        metric="Mean absolute Euler channel differences in degrees wrapped into [-180, 180), "
               "averaged over axes, frames and non-copied joints. Cosine compares flattened signed "
               "wrapped (Happiness - Neutral) and (Sadness - Neutral) changes within a window. "
               "Speed is mean absolute wrapped first difference per native frame. "
               "Each window has equal weight. None of the generated targets is a ground truth.",
        device="cpu", torch=torch.__version__, numpy=np.__version__,
        sha256={p.name: file_hash(p) for p in files}, all_windows_sha256=digest.hexdigest(),
        conditions=CONDITIONS, style_multiplier=defaults.style_multiplier, frames=FRAMES,
        native_fps=sorted(set(r["fps"] for r in rows)),
        speakers=Counter(r["speaker_id"] for r in rows), source_labels=Counter(r["emotion"] for r in rows),
        anchor_input_delta_l2={name: (vector - conditions[0]).double().norm().item()
                               for name, vector in zip(CONDITIONS[1:], conditions[1:])},
        anchor_input_delta_cosine=cosine(conditions[1] - conditions[0], conditions[2] - conditions[0]),
        copied_joints_verified_exact=True, max_abs_repeat_neutral_error_deg=max_repeat_error,
        joint_groups=groups, all_sources=summarize(records),
        neutral_sources=summarize([r for r in records if r["source_label"] == "neutral"]),
        recordings=records,
    )
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(out, result["anchor_input_delta_cosine"], max_repeat_error)
    for key in ("all_sources", "neutral_sources"):
        print(key, result[key]["n"])
        for k in ("all_free", "spine_neck_head", "arms", "legs"):
            print(k, {m: round(v["mean"], 6) for m, v in result[key][k].items() if m != "counts"})
        print(result[key]["all_free"]["counts"])


if __name__ == "__main__":
    main()
