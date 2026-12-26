"""Train reference-conditioned limb controls after independent probe confirmation."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from limb_training.conditioned import ConditionedMotion, load_baseline
from limb_training.conditioned_data import VerifiedMotionDataset
from limb_training.config import PROJECT_ROOT, file_hash
from limb_training.geometry import angular_error_degrees, rotation_6d_to_matrix
from limb_training.recording_features import MotionFeatures
from limb_training.sadness_data import coverage_weights
from limb_training.train_conditioned import require_disjoint, save_checkpoint
from limb_training.train_paired_sadness_probe import (
    TRAIN_REFERENCE_PROMPTS, VALIDATION_REFERENCE_PROMPTS, descriptors, reserve_references,
)
from limb_training.train_recording_probe import prompt_indices, read_windows, reconstruct_clips, scripted_rows
from limb_training.train_three_class import CLASSES, OFFICIAL_IDS, PROBE_GATE, TAXONOMY, labels, metrics, passes, pilot_rows, write_report


def series_inputs(values):
    batch, clips, frames, channels = values.shape
    reduced = F.avg_pool1d(values.reshape(batch * clips, frames, channels).transpose(1, 2), 4, 4)
    return reduced.transpose(1, 2).reshape(batch, clips, frames // 4, channels)


@torch.no_grad()
def reconstructed_bags(rows, base, args, device, subset=None):
    windows = [read_windows(row, args.frames, args.clips, args.fps) for row in rows]
    motion, velocity = (torch.stack(items) for items in zip(*windows))
    if subset is not None:
        motion, velocity = motion[:, subset], velocity[:, subset]
    return reconstruct_clips(base, motion.flatten(0, 1).to(device), velocity.flatten(0, 1).to(device),
                             args.baseline_window).reshape_as(motion)


def motion_series(extractor, bags):
    series = extractor(bags.flatten(0, 1))
    return series.reshape(*bags.shape[:2], *series.shape[1:])


@torch.no_grad()
def extract_reference(rows, base, extractor, args, device):
    if len(rows) != 2 or len({row["speaker_id"] for row in rows}) != 1 or any(row["emotion"] != "neutral" for row in rows):
        raise ValueError("Supply two verified neutral recordings from the same performer")
    motion = reconstructed_bags(rows, base, args, device)
    return descriptors(series_inputs(motion_series(extractor, motion))).mean(0)


def relative_logits(head, series, anchors):
    contrast = descriptors(series_inputs(series)) - anchors
    standard = ((contrast - head["mean"]) / head["scale"]).clamp(-8, 8)
    return standard @ head["coef"][:-1] + head["coef"][-1]


def apply_controls(model, base, source, target, reference, strengths=None):
    clips = base.shape[1]
    moved = model.apply_to_baseline(base.flatten(0, 1), source.repeat_interleave(clips),
                                    target.repeat_interleave(clips), strengths, reference.repeat_interleave(clips, dim=0))
    return moved.reshape_as(base)


def reference_ids(references):
    return {speaker: [row["recording_id"] for row in rows] for speaker, rows in references.items()}


def verify_probe_protocol(checkpoint, validation_refs, train_refs, hashes, baseline_hash):
    protocol = checkpoint["protocol"]
    label_indices = protocol.get("annotated_index_sha256", protocol.get("label_index_sha256"))
    if (tuple(checkpoint["taxonomy"]) != TAXONOMY or protocol["baseline_sha256"] != baseline_hash
            or label_indices != hashes or protocol["references"] != {
                "train": reference_ids(train_refs), "validation": reference_ids(validation_refs)}
            or protocol["test_evaluated"]):
        raise ValueError("Guidance checkpoint and paired-data provenance differ")


@torch.no_grad()
def transfer_evaluation(model, validation, evaluate, extractor):
    changes = Counter()
    frames = 0
    scores = {"relative": [], "independent": []}
    controls = True
    for base, source, reference, anchor, audit_anchor in validation:
        base_matrix = rotation_6d_to_matrix(base)
        before = evaluate(motion_series(extractor, base), anchor, audit_anchor)
        controls &= torch.equal(apply_controls(model, base, source, source, reference), base)
        for offset in range(1, CLASSES):
            target = (source + offset) % CLASSES
            moved = apply_controls(model, base, source, target, reference)
            if not torch.isfinite(moved).all():
                raise ValueError("Nonfinite predicted motion")
            after = evaluate(motion_series(extractor, moved), anchor, audit_anchor)
            for name in scores:
                scores[name].append((target.cpu(), before[name].softmax(1).cpu(), after[name].softmax(1).cpu()))
            angle = angular_error_degrees(rotation_6d_to_matrix(moved), base_matrix)
            frames += angle.shape[0] * angle.shape[1] * angle.shape[2]
            for name in model.adapters:
                ids = getattr(model.baseline, name + "_outputs")
                changes[name] += angle.index_select(-1, ids).mean(-1).sum().item()
    report = {"mean_local_change_degrees": {part: angle / frames for part, angle in changes.items()},
              "source_equals_target_preserves_baseline": bool(controls), "probes": {}}
    for name, batches in scores.items():
        target, before, after = (torch.cat(items) for items in zip(*batches))
        difference = (after - before).gather(1, target[:, None]).flatten()
        report["probes"][name] = {"unchanged": metrics(before.argmax(1), target),
                                  "conditioned": metrics(after.argmax(1), target),
                                  "target_probability_gain": {label: float(difference[target == i].mean())
                                                              for i, label in enumerate(TAXONOMY)}}
    return report


def train(args, base, extractor, train_rows, val_rows, train_refs, val_refs, relative, temporal, report, device):
    train_ref = {s: extract_reference(rows, base, extractor, args, device) for s, rows in train_refs.items()}
    val_ref = {s: extract_reference(rows, base, extractor, args, device) for s, rows in val_refs.items()}
    unique_refs = torch.stack(tuple(train_ref.values()))
    mean, scale = unique_refs.mean(0), unique_refs.std(0, unbiased=False).clamp_min(1e-3)
    model = ConditionedMotion(base, classes=CLASSES, limit=0.12, reference_channels=mean.numel()).to(device)
    optimizer = torch.optim.AdamW(model.adapters.parameters(), lr=0.0007)
    weights = coverage_weights(train_rows, TAXONOMY)
    relative = {name: value.to(device=device, dtype=torch.float32) if isinstance(value, torch.Tensor) else value
                for name, value in relative.items()}
    normalize = lambda anchor: ((anchor - mean) / scale).clamp(-5, 5)

    @torch.no_grad()
    def temporal_anchor(rows):
        bags = reconstructed_bags(rows, base, args, device)
        return temporal.reference(motion_series(extractor, bags).unsqueeze(0))[0]

    audit_val_refs = {speaker: temporal_anchor(rows) for speaker, rows in val_refs.items()}
    validation = []
    for start in range(0, len(val_rows), 4):
        rows = val_rows[start:start + 4]
        anchors = torch.stack([val_ref[row["speaker_id"]] for row in rows])
        audits = torch.stack([audit_val_refs[row["speaker_id"]] for row in rows])
        validation.append((reconstructed_bags(rows, base, args, device), labels(rows).to(device), normalize(anchors), anchors, audits))

    def evaluate(series, anchor, audit):
        return {"relative": relative_logits(relative, series, anchor), "independent": temporal(series, audit)}

    best = -float("inf")
    report["adapter_history"] = []
    for epoch in range(1, args.epochs + 1):
        rng = torch.Generator().manual_seed(8100 + epoch)
        draws = torch.multinomial(weights, 144, replacement=True, generator=rng)
        for idx in draws.split(6):
            rows = [train_rows[i] for i in idx]
            chosen = torch.randperm(args.clips, generator=rng)[:6]
            before = reconstructed_bags(rows, base, args, device, chosen)
            source = labels(rows).to(device)
            target = (source + torch.randint(1, CLASSES, source.shape, generator=rng).to(device)) % CLASSES
            anchors = torch.stack([train_ref[row["speaker_id"]] for row in rows])
            optimizer.zero_grad(set_to_none=True)
            moved = apply_controls(model, before, source, target, normalize(anchors))
            residual = moved - before
            change = residual.square().mean()
            smoothness = residual.diff(dim=2).square().mean()
            recognition = F.cross_entropy(relative_logits(relative, motion_series(extractor, moved), anchors), target)
            loss = recognition + 45 * change + 120 * smoothness
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite adapter loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.adapters.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        audit = transfer_evaluation(model, validation, evaluate, extractor)
        gain = audit["probes"]["relative"]["target_probability_gain"]
        max_change = max(audit["mean_local_change_degrees"].values())
        selection = sum(gain.values()) / CLASSES - 0.015 * max_change
        report["adapter_history"].append({"epoch": epoch, "selection": selection, "validation": audit})
        checkpoint = {"phase": "paired_neutral_three_class", "epoch": epoch, "adapters": model.adapters.state_dict(),
                      "classes": CLASSES, "taxonomy": TAXONOMY, "official_ids": OFFICIAL_IDS, "limit": model.limit,
                      "baseline_path": str(args.baseline.resolve()), "baseline_sha256": report["baseline_sha256"],
                      "baseline_reconstruction": "hann_overlap", "label_root": str(args.labels.resolve()),
                      "label_sha256": report["annotated_index_sha256"], "context_windows": args.frames // args.baseline_window,
                      "smoke_run": False, "scripted_only": True, "neutral_reference_required": True,
                      "neutral_ref_feature_mean": mean.cpu(), "neutral_ref_feature_scale": scale.cpu(),
                      "neutral_ref_frames": args.frames, "neutral_ref_clips": args.clips,
                      "reference_recordings_by_speaker": reference_ids(val_refs),
                      "conditioning": "explicit source/target labels and neutral motion summary"}
        save_checkpoint(checkpoint, args.run_dir / "last.pt")
        if selection > best:
            best = selection
            report["selected_adapter"] = report["adapter_history"][-1]
            save_checkpoint(checkpoint, args.run_dir / "best.pt")
        write_report(args.run_dir / "report.json", report)
        independent = audit["probes"]["independent"]["target_probability_gain"]
        print(f"adapter {epoch}/{args.epochs} max_part_change={max_change:.2f}deg independent_gain={independent}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--guidance", type=Path, default=Path("runs/limb_paired_sadness_20261212/heads.pt"))
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/limb_reconstruction/last.pt"))
    parser.add_argument("--labels", type=Path, default=Path("manifests/emotion_audit"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if any(args.run_dir.iterdir()):
        parser.error("Use an empty output directory")
    torch.manual_seed(7200)
    torch.set_num_threads(3)
    device = torch.device(args.device)
    base, base_checkpoint = load_baseline(args.baseline, device)
    motion = base_checkpoint["config"]["motion"]
    args.frames, args.clips = 128, 12
    args.fps, args.baseline_window = motion["target_fps"], motion["window_frames"]
    config = SimpleNamespace(**vars(args))
    datasets = [VerifiedMotionDataset(base_checkpoint["cache_root"], split, args.labels, args.frames, args.frames)
                for split in ("beat_train", "beat_validation")]
    require_disjoint(*datasets)
    training, validation = (scripted_rows(dataset) for dataset in datasets)
    keep, _ = prompt_indices(training, validation)
    train_rows, train_refs, _ = reserve_references(pilot_rows([training[i] for i in keep]), TRAIN_REFERENCE_PROMPTS)
    val_rows, val_refs, _ = reserve_references(pilot_rows(validation), VALIDATION_REFERENCE_PROMPTS)
    baseline_hash = file_hash(args.baseline)
    label_hashes = {name: data.label_index_sha256 for name, data in zip(("train", "validation"), datasets)}
    guidance = torch.load(args.guidance, map_location="cpu", weights_only=True)
    verify_probe_protocol(guidance, val_refs, train_refs, label_hashes, baseline_hash)
    from limb_training.train_paired_temporal import load_temporal_probe
    temporal = load_temporal_probe(args.independent, device)
    skeleton = json.loads((PROJECT_ROOT / base_checkpoint["config"]["skeleton"]).read_text(encoding="utf-8"))
    extractor = MotionFeatures(skeleton, args.fps).to(device)
    temporal_checkpoint = torch.load(args.independent, map_location="cpu", weights_only=True)
    verify_probe_protocol(temporal_checkpoint, val_refs, train_refs, label_hashes, baseline_hash)
    if temporal_checkpoint["protocol"]["validation_query_recordings"] != [row["recording_id"] for row in val_rows]:
        raise ValueError("Independent checkpoint was validated on different query recordings")
    relative = {name: value.to(device=device, dtype=torch.float32) if isinstance(value, torch.Tensor) else value
                for name, value in guidance["models"]["relative"].items()}
    guidance_scores, independent_scores = verify_scores(relative, temporal, extractor, base, val_refs, val_rows,
                                                       config, device)
    report = {"status": "validation_gate_failed", "taxonomy": TAXONOMY, "validation_gate": PROBE_GATE,
              "condition": "two separate neutral reference takes per performer", "test_evaluated": False,
              "validation_recordings": dict(Counter(row["emotion"] for row in val_rows)),
              "baseline_sha256": baseline_hash, "annotated_index_sha256": label_hashes,
              "probe_checkpoints": {str(path): file_hash(path) for path in (args.guidance, args.independent)},
              "probes": {"relative": guidance_scores, "independent": independent_scores}}
    report["probe_gate_passed"] = all(passes(scores) for scores in report["probes"].values())
    write_report(args.run_dir / "report.json", report)
    if not report["probe_gate_passed"]:
        print("Paired validation gate failed. No limb controls trained.", flush=True)
        return
    print("Both calibrated probes passed. Training limb controls.", flush=True)
    report["status"] = "training_adapters"
    write_report(args.run_dir / "report.json", report)
    train(config, base, extractor, train_rows, val_rows, train_refs, val_refs, guidance["models"]["relative"],
          temporal, report, device)
    report["status"] = "adapters_trained"
    write_report(args.run_dir / "report.json", report)


def verify_scores(relative, temporal, extractor, baseline, val_refs, rows, args, device):
    original_probe, independent_probe = {}, {}
    with torch.no_grad():
        for domain in ("original", "reconstructed"):
            def get_series(selected):
                if domain == "reconstructed":
                    return motion_series(extractor, reconstructed_bags(selected, baseline, args, device))
                poses = torch.stack([read_windows(row, args.frames, args.clips, args.fps)[0] for row in selected]).to(device)
                return motion_series(extractor, poses)

            neutral = {speaker: get_series(matches) for speaker, matches in val_refs.items()}
            references = {speaker: temporal.reference(values.unsqueeze(0))[0] for speaker, values in neutral.items()}
            descriptor_anchors = {speaker: descriptors(series_inputs(values)).mean(0) for speaker, values in neutral.items()}
            relative_predictions, independent_predictions = [], []
            for index in range(0, len(rows), 4):
                batch = rows[index:index + 4]
                anchors = torch.stack([references[row["speaker_id"]] for row in batch])
                descriptors_for_batch = torch.stack([descriptor_anchors[row["speaker_id"]] for row in batch])
                query = get_series(batch)
                independent_predictions.append(temporal(query, anchors).argmax(1).cpu())
                relative_predictions.append(relative_logits(relative, query, descriptors_for_batch).argmax(1).cpu())
            original_probe[domain] = metrics(torch.cat(relative_predictions), labels(rows))
            independent_probe[domain] = metrics(torch.cat(independent_predictions), labels(rows))
    return original_probe, independent_probe


if __name__ == "__main__":
    main()
