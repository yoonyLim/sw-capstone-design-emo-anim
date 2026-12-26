"""Fit bounded body-style controls to verified training motion."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from limb_training.conditioned import load_baseline
from limb_training.conditioned_data import VerifiedMotionDataset
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.geometry import angular_error_degrees, forward_kinematics, rotation_6d_to_matrix
from limb_training.train_conditioned import require_disjoint, save_checkpoint
from limb_training.train_paired_sadness_probe import TRAIN_REFERENCE_PROMPTS, VALIDATION_REFERENCE_PROMPTS, reserve_references
from limb_training.train_recording_probe import prompt_indices, scripted_rows
from limb_training.train_three_class import add_recovered_rows, pilot_rows, write_report
from limb_training.train_paired_adapters import reconstructed_bags


STYLES = {"expansive": "happiness", "subdued": "sadness"}
TAXONOMY = ("neutral", "happiness", "sadness")
FIT_VERSION = "paired_upper_body_style_v1"
CAP_DEGREES = 12.0
MINIMUM_EFFECT = 0.05
QUALITY = {"minimum_wrist_speed_change": 0.05, "minimum_speed_trace_correlation": 0.85,
           "max_local_rotation_delta_degrees": CAP_DEGREES, "required_identity": True,
           "required_foot_joint_positions_unchanged": True}


def joint_groups(skeleton):
    names = {joint["name"]: i for i, joint in enumerate(skeleton["joints"])}
    return {side.lower() + "_arm": [names[side + joint] for joint in ("Shoulder", "Arm", "ForeArm", "Hand")]
            for side in ("Left", "Right")}


class EmpiricalStyle:
    """Scale arm motion about its clip-centered rotations and keep other joints fixed."""

    taxonomy = TAXONOMY

    def __init__(self, baseline, base_checkpoint, profile):
        self.baseline = baseline
        self.base_checkpoint = base_checkpoint
        self.profile = profile

    @torch.no_grad()
    def apply(self, base, target, strength=1.0, part_strengths=None):
        target = {value: name for name, value in STYLES.items()}.get(target, target)
        if target not in ("neutral", *STYLES):
            raise ValueError(f"Unknown style {target!r}")
        if base.ndim != 4 or base.shape[1] < 1 or base.shape[2:] != (self.baseline.joints, 6):
            raise ValueError("Expected [batch,time,joints,6] motion")
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Style strength must be between zero and one")
        parts = list(self.baseline.parts)
        if part_strengths is None:
            part_strengths = torch.ones(len(parts))
        if (part_strengths.shape != (len(parts),) or not torch.isfinite(part_strengths).all()
                or (part_strengths < 0).any() or (part_strengths > 1).any()):
            raise ValueError("Expected one strength in [0,1] per body part")
        if strength == 0 or target == "neutral":
            return base
        result = base.clone()
        for part, joints in self.profile["groups"].items():
            amount = strength * float(part_strengths[parts.index(part)])
            gain = self.profile["factors"][target][part]
            if amount == 0 or gain == 1:
                continue
            indices = torch.tensor(joints, device=base.device)
            values = base.index_select(2, indices).float()
            rotation = rotation_6d_to_matrix(values)
            center = rotation_6d_to_matrix(values.mean(1, keepdim=True))
            relative = rotation @ center.transpose(-1, -2)
            shape = relative.shape
            difference = Rotation.from_matrix(relative.reshape(-1, 3, 3).cpu().numpy()).as_rotvec()
            delta = difference * (amount * (gain - 1))
            norm = np.linalg.norm(delta, axis=-1, keepdims=True)
            delta *= np.minimum(1, np.deg2rad(CAP_DEGREES) * amount / np.maximum(norm, 1e-12))
            correction = Rotation.from_rotvec(delta).as_matrix().reshape(shape)
            adjusted = torch.as_tensor(correction, device=base.device, dtype=rotation.dtype) @ rotation
            result.index_copy_(2, indices, adjusted[..., :2, :].flatten(-2).to(base.dtype))
        return result


def load_style(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != FIT_VERSION or tuple(checkpoint["taxonomy"]) != TAXONOMY:
        raise ValueError("Incompatible style checkpoint")
    base_path = Path(checkpoint["baseline_path"])
    if file_hash(base_path) != checkpoint["baseline_sha256"]:
        raise ValueError("The frozen reconstruction checkpoint changed")
    base, frozen = load_baseline(base_path, device)
    return EmpiricalStyle(base, frozen, checkpoint)


def motion_activity(bags, indices, lag=12):
    """Use angular change at a gesture timescale, with one value per take."""
    values = bags[..., indices, :].float()
    matrices = rotation_6d_to_matrix(values)
    return angular_error_degrees(matrices[:, :, lag:], matrices[:, :, :-lag]).mean((1, 2, 3))


@torch.no_grad()
def recording_activity(rows, base, args, device, groups):
    result = []
    for start in range(0, len(rows), 4):
        bags = reconstructed_bags(rows[start:start + 4], base, args, device)
        measures = torch.stack([motion_activity(bags, indices) for indices in groups.values()], dim=1)
        result.extend(dict(zip(groups, item)) for item in measures.tolist())
    return result


def style_profiles(rows, samples, references, groups):
    by_style_actor = defaultdict(list)
    all_actor = defaultdict(list)
    for row, value in zip(rows, samples):
        speaker = row["speaker_id"]
        log_ratios = np.log([(value[part] + 0.3) / (references[speaker][part] + 0.3) for part in groups])
        by_style_actor[row["emotion"], speaker].append(log_ratios)
        all_actor[speaker].append(log_ratios)
    fitted, evidence = {}, {}
    for style, label in STYLES.items():
        sign = 1 if style == "expansive" else -1
        known = {actor: np.median(values, axis=0) for (emotion, actor), values in by_style_actor.items() if emotion == label}
        paired = np.stack(tuple(known.values()))
        evidence[style] = {}
        fitted[style] = {}
        for i, part in enumerate(groups):
            typical = float(np.median(paired[:, i]))
            support = int((sign * paired[:, i] > 0).sum())
            if support >= len(paired) * 0.625 and sign * typical >= np.log(1.10):
                effect = typical
                origin = "median performer-matched log ratio for the named training category"
            else:
                quantile = 0.80 if sign > 0 else 0.20
                per_actor = [np.quantile(values, quantile, axis=0)[i] for values in all_actor.values()]
                effect = float(np.median(per_actor))
                origin = "performer-balanced quantile of measured training activity across all pilot categories"
            # Keep the fit within a modest range and weaken the empirically measured shift.
            adjusted = float(np.exp(np.clip(0.85 * effect, np.log(0.72), np.log(1.38))))
            use = adjusted if sign * (adjusted - 1) >= MINIMUM_EFFECT else 1.0
            fitted[style][part] = use
            evidence[style][part] = {"training_category": label, "performers": len(paired), "signed_support": support,
                                     "category_median_ratio": float(np.exp(typical)), "source": origin,
                                     "selected_empirical_ratio": float(np.exp(effect)), "applied_gain": use}
    return fitted, evidence


def wrist_stats(base, styled, offsets, parents, wrists, feet, fps):
    matrix = rotation_6d_to_matrix(base)
    new_matrix = rotation_6d_to_matrix(styled)
    original = forward_kinematics(matrix, offsets, parents)
    moved = forward_kinematics(new_matrix, offsets, parents)
    def wrist_speed(values):
        return values[:, :, wrists].diff(dim=1).norm(dim=-1) * fps
    before, after = wrist_speed(original), wrist_speed(moved)
    a, b = before.flatten(), after.flatten()
    correlation = ((a - a.mean()) * (b - b.mean())).sum() / ((a - a.mean()).norm() * (b - b.mean()).norm()).clamp_min(1e-9)
    error = angular_error_degrees(new_matrix, matrix)
    error[(styled == base).all(dim=-1)] = 0
    return {"wrist_speed_ratio": float(after.mean() / before.mean().clamp_min(1e-9)),
            "wrist_speed_trace_correlation": float(correlation), "mean_local_change_degrees": float(error.mean()),
            "max_local_change_degrees": float(error.max()),
            "max_foot_joint_displacement_m": float((moved[:, :, feet] - original[:, :, feet]).norm(dim=-1).max())}


@torch.no_grad()
def evaluate(model, rows, args, device, skeleton):
    names = {joint["name"]: i for i, joint in enumerate(skeleton["joints"])}
    parents = [joint["parent"] for joint in skeleton["joints"]]
    wrists = [names[side + "Hand"] for side in ("Left", "Right")]
    feet = [names[side + joint] for side in ("Left", "Right") for joint in ("Foot", "ToeBase")]
    report = {name: [] for name in STYLES}
    changed = {index for joints in model.profile["groups"].values() for index in joints}
    fixed = [i for i in range(model.baseline.joints) if i not in changed]
    identity = True
    for row in rows:
        signal = reconstructed_bags([row], model.baseline, args, device)[0]
        offsets_np = np.load(Path(row["cache_directory"]) / "offsets.npy", allow_pickle=False)
        offsets = torch.from_numpy(offsets_np).to(device)
        identity &= torch.equal(signal, model.apply(signal, "neutral"))
        identity &= torch.equal(signal, model.apply(signal, "subdued", 0))
        off = torch.zeros(len(model.baseline.parts))
        identity &= torch.equal(signal, model.apply(signal, "expansive", part_strengths=off))
        for name in STYLES:
            styled = model.apply(signal, name)
            if not torch.isfinite(styled).all():
                raise ValueError("Nonfinite output")
            identity &= torch.equal(styled[:, :, fixed], signal[:, :, fixed])
            stats = wrist_stats(signal, styled, offsets, parents, wrists, feet, args.fps)
            report[name].append({"recording_id": row["recording_id"], "speaker_id": row["speaker_id"], **stats})
    identity = bool(identity)
    summaries = {}
    for name, samples in report.items():
        values = {key: np.asarray([item[key] for item in samples]) for key in samples[0] if key not in ("recording_id", "speaker_id")}
        direction = (values["wrist_speed_ratio"] >= 1 + MINIMUM_EFFECT if name == "expansive"
                     else values["wrist_speed_ratio"] <= 1 - MINIMUM_EFFECT)
        summaries[name] = {"neutral_recordings": len(samples), "effect_count": int(direction.sum()),
                           "median_wrist_speed_ratio": float(np.median(values["wrist_speed_ratio"])),
                           "median_speed_trace_correlation": float(np.median(values["wrist_speed_trace_correlation"])),
                           "lowest_speed_trace_correlation": float(values["wrist_speed_trace_correlation"].min()),
                           "max_local_change_degrees": float(values["max_local_change_degrees"].max()),
                           "max_foot_joint_displacement_m": float(values["max_foot_joint_displacement_m"].max())}
        summaries[name]["passed"] = bool(direction.mean() >= 0.8
                                         and summaries[name]["lowest_speed_trace_correlation"] >= QUALITY["minimum_speed_trace_correlation"]
                                         and summaries[name]["max_local_change_degrees"] <= CAP_DEGREES + 0.03
                                         and summaries[name]["max_foot_joint_displacement_m"] <= 1e-6 and identity)
    return {"identity_and_fixed_joints_passed": identity, "summary": summaries, "per_recording": report,
            "passed": all(item["passed"] for item in summaries.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/limb_reconstruction/last.pt"))
    parser.add_argument("--labels", type=Path, default=Path("manifests/emotion_audit"))
    parser.add_argument("--recovered", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    options = parser.parse_args()
    options.run_dir.mkdir(parents=True, exist_ok=True)
    if any(options.run_dir.iterdir()):
        parser.error("Use an empty run directory")
    torch.set_num_threads(3)
    device = torch.device(options.device)
    base, frozen = load_baseline(options.baseline, device)
    motion = frozen["config"]["motion"]
    args = SimpleNamespace(frames=128, clips=12, fps=motion["target_fps"], baseline_window=motion["window_frames"])
    data = [VerifiedMotionDataset(frozen["cache_root"], split, options.labels, args.frames, args.frames)
            for split in ("beat_train", "beat_validation")]
    require_disjoint(*data)
    train, val = (scripted_rows(dataset) for dataset in data)
    include, excluded_prompts = prompt_indices(train, val)
    strict = [train[index] for index in include]
    if options.recovered:
        strict = add_recovered_rows(strict, train, val, options.recovered)
    train_rows, reference_rows, _ = reserve_references(pilot_rows(strict), TRAIN_REFERENCE_PROMPTS)
    val_rows, _, _ = reserve_references(pilot_rows(val), VALIDATION_REFERENCE_PROMPTS)
    neutral = [row for row in val_rows if row["emotion"] == "neutral"]
    skeleton = json.loads((PROJECT_ROOT / frozen["config"]["skeleton"]).read_text(encoding="utf-8"))
    groups = joint_groups(skeleton)
    anchors = {}
    for speaker, rows in reference_rows.items():
        activity = recording_activity(rows, base, args, device, groups)
        anchors[speaker] = {part: float(np.median([value[part] for value in activity])) for part in groups}
    print(f"Fit on {len(train_rows)} takes with {len(anchors)} performer references", flush=True)
    sample = recording_activity(train_rows, base, args, device, groups)
    factors, evidence = style_profiles(train_rows, sample, anchors, groups)
    checkpoint = {"version": FIT_VERSION, "taxonomy": TAXONOMY, "groups": groups, "factors": factors,
                  "baseline_path": str(options.baseline.resolve()), "baseline_sha256": file_hash(options.baseline),
                  "label_root": str(options.labels.resolve()), "label_sha256": {name: ds.label_index_sha256
                                                                                 for name, ds in zip(("train", "validation"), data)},
                  "reference_recordings": {s: [row["recording_id"] for row in rows] for s, rows in reference_rows.items()}}
    report = {"purpose": "explicit upper-body gesture amplitude control", "profiles": evidence, "quality_gate": QUALITY,
              "minimum_fraction_of_validation_takes_with_directional_effect": 0.80,
              "training_cohort": dict(Counter(row["emotion"] for row in train_rows)),
              "train_speakers": sorted(anchors, key=int), "excluded_validation_prompts": excluded_prompts,
              "baseline_sha256": checkpoint["baseline_sha256"], "label_sha256": checkpoint["label_sha256"],
              "recovery_sha256": file_hash(options.recovered) if options.recovered else None,
              "test_evaluated": False, "emotion_recognition_evaluated": False}
    model = EmpiricalStyle(base, frozen, checkpoint)
    print(f"Learned gains: {factors}; measuring {len(neutral)} held-out neutral takes", flush=True)
    report["validation"] = evaluate(model, neutral, args, device, skeleton)
    filename = options.run_dir / "style_controls.pt"
    checkpoint["quality_passed"] = report["validation"]["passed"]
    if checkpoint["quality_passed"]:
        save_checkpoint(checkpoint, filename)
    write_report(options.run_dir / "report.json", report)
    print(json.dumps(report["validation"]["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
