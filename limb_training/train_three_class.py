"""Validate and condition motion on neutral, happiness and sadness in BEAT."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from limb_training.conditioned import ConditionedMotion, load_baseline
from limb_training.conditioned_data import EMOTIONS, VerifiedMotionDataset
from limb_training.config import PROJECT_ROOT, file_hash, read_jsonl
from limb_training.geometry import angular_error_degrees, rotation_6d_to_matrix
from limb_training.recording_features import MotionFeatures, summarize_motion
from limb_training.sadness_data import activity_candidate_indices, choose_clips, coverage_weights
from limb_training.train_conditioned import require_disjoint, save_checkpoint
from limb_training.train_recording_probe import (
    RecordingProbe, extract, prompt_indices, read_windows, reconstruct_clips, scripted_rows,
)


TAXONOMY = ("neutral", "happiness", "sadness")
CLASSES = len(TAXONOMY)
OFFICIAL_IDS = tuple(EMOTIONS.index(name) for name in TAXONOMY)
PROBE_GATE = {"balanced_accuracy": 0.50, "min_class_recall": 0.40}
COVERAGE_REGIONS = 9
COVERAGE_STRATA = 3


def write_report(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def pilot_rows(rows):
    return [{**row, "pilot_class": OFFICIAL_IDS.index(row["emotion_id"])}
            for row in rows if row["emotion_id"] in OFFICIAL_IDS]


def labels(rows):
    return torch.tensor([row["pilot_class"] for row in rows], dtype=torch.long)


def add_recovered_rows(strict_rows, all_training, validation, recovery_index):
    """Admit audited training-only derived rows into this experiment."""
    rows = read_jsonl(recovery_index)
    report = json.loads(recovery_index.with_name("recovery_report.json").read_text(encoding="utf-8"))
    if (report["scope"] != "train only" or report["training_index_sha256"] != file_hash(recovery_index)
            or report["recovered_recordings"] != len(rows)):
        raise ValueError("Recovery index differs from its training provenance")
    recorded = {item["recording_id"]: item for item in report["records"] if item["status"] == "recovered_for_training"}
    training_speakers = {row["speaker_id"] for row in all_training}
    validation_speakers = {row["speaker_id"] for row in validation}
    validation_prompts = {prompt for row in validation for prompt in range(row["prompt_start"], row["prompt_end"] + 1)}
    used = {row["recording_id"] for row in strict_rows}
    checked = []
    for row in scripted_rows(argparse.Namespace(rows=rows)):
        evidence = recorded.get(row["recording_id"], {})
        metadata = json.loads((Path(row["cache_directory"]) / "metadata.json").read_text(encoding="utf-8"))
        if (row["emotion"] != "sadness" or row["emotion_id"] != OFFICIAL_IDS[-1]
                or row["emotion_annotation_status"] != "official_csv_and_documented_filename_agree"
                or row["recovery_status"] != "training_only_verified_complete_BVH_prefix"
                or evidence.get("annotation_sha256") != row["emotion_annotation_sha256"]
                or evidence.get("usable_seconds") != row["emotion_annotation_duration_seconds"]
                or metadata["recipe_id"] != row["recipe_id"] or metadata["frames"] != row["cache_frames"]
                or row["speaker_id"] not in training_speakers or row["speaker_id"] in validation_speakers
                or row["recording_id"] in used
                or not validation_prompts.isdisjoint(range(row["prompt_start"], row["prompt_end"] + 1))):
            raise ValueError(f"Recovery row does not belong in the strict training cohort: {row['recording_id']}")
        checked.append(row)
        used.add(row["recording_id"])
    if not rows or len(checked) != len(rows):
        raise ValueError("Recovery index must contain only eligible scripted sadness rows")
    return strict_rows + checked


def metrics(predictions, targets):
    confusion = (targets * CLASSES + predictions).bincount(minlength=CLASSES ** 2).reshape(CLASSES, CLASSES)
    counts = confusion.sum(1)
    recall = confusion.diag() / counts.clamp_min(1)
    return {"balanced_accuracy": float(recall[counts > 0].mean()), "accuracy": float((predictions == targets).float().mean()),
            "recall": {name: float(recall[i]) for i, name in enumerate(TAXONOMY) if counts[i]},
            "support": dict(zip(TAXONOMY, counts.tolist())), "confusion": confusion.tolist()}


def passes(scores):
    return all(len(domain["recall"]) == CLASSES
               and domain["balanced_accuracy"] >= PROBE_GATE["balanced_accuracy"]
               and min(domain["recall"].values()) >= PROBE_GATE["min_class_recall"] for domain in scores.values())


@torch.no_grad()
def score_probe(model, groups, kind, rows, device, batch_size):
    model.eval()
    truth = labels(rows)
    result = {}
    for domain, features in groups.items():
        predicted = torch.cat([model(batch.to(device)).argmax(1).cpu() for batch in features[kind].split(batch_size)])
        result[domain] = metrics(predicted, truth)
        result[domain]["by_speaker"] = {}
        for speaker in sorted({row["speaker_id"] for row in rows}):
            mask = torch.tensor([row["speaker_id"] == speaker for row in rows])
            result[domain]["by_speaker"][speaker] = metrics(predicted[mask], truth[mask])
    return result


def priority(scores):
    accuracy = min(score["balanced_accuracy"] for score in scores.values())
    recall = min(min(score["recall"].values()) for score in scores.values())
    # Pick the best feasible checkpoint if one exists, otherwise keep the most informative result.
    return passes(scores), accuracy, recall


def fit_probe(kind, train, val, train_rows, val_rows, args, device):
    torch.manual_seed(2026 + (kind == "summary"))
    original, reconstructed = (train[domain][kind] for domain in ("original", "reconstructed"))
    dims = tuple(range(original.ndim - 1))
    mean = (original.mean(dims) + reconstructed.mean(dims)) / 2
    variance = ((original - mean).square().mean(dims) + (reconstructed - mean).square().mean(dims)) / 2
    model = RecordingProbe(original.shape[-1], kind, mean, variance.sqrt().clamp_min(1e-3), classes=CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    truth = labels(train_rows)
    weights = coverage_weights(train_rows, TAXONOMY) if args.coverage else 1.0 / truth.bincount(minlength=CLASSES)[truth]
    if args.coverage:
        ordered = activity_candidate_indices(train["original"]["activity"], COVERAGE_REGIONS, COVERAGE_STRATA)
    else:
        ordered = torch.arange(len(truth))
    best, history = (False, -1.0, -1.0), []
    checkpoint_path = args.run_dir / f"{kind}_probe.pt"
    for epoch in range(1, args.probe_epochs + 1):
        model.train()
        rng = torch.Generator().manual_seed(3500 + epoch)
        sampler = WeightedRandomSampler(weights, len(truth), generator=rng)
        loader = DataLoader(TensorDataset(original, reconstructed, truth, ordered), batch_size=args.batch_size, sampler=sampler)
        for raw, base, target, clip_order in loader:
            original_sample = torch.rand((len(target),) + (1,) * (raw.ndim - 1), generator=rng) >= 0.5
            views = torch.where(original_sample, raw, base)
            if args.coverage:
                views = choose_clips(views, clip_order, rng)
            else:
                selected = torch.randperm(args.clips, generator=rng)[:args.clips * 3 // 4]
                views = views[:, selected]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(views.to(device)), target.to(device), label_smoothing=0.05)
            loss.backward()
            optimizer.step()
        scores = score_probe(model, val, kind, val_rows, device, args.batch_size)
        current = priority(scores)
        history.append({"epoch": epoch, "passed": current[0], "min_balanced_accuracy": current[1], "min_class_recall": current[2]})
        if current > best:
            best = current
            save_checkpoint({"kind": kind, "taxonomy": TAXONOMY, "official_ids": OFFICIAL_IDS, "epoch": epoch,
                             "state": model.state_dict(), "baseline_sha256": args.baseline_sha256,
                             "label_sha256": args.label_sha256, "validation": scores,
                             "training_coverage": args.coverage, "recovered_index_sha256": args.recovered_index_sha256}, checkpoint_path)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.probe_epochs:
            print(f"{kind} epoch={epoch}/{args.probe_epochs} min_balanced={current[1]:.3f} "
                  f"min_recall={current[2]:.3f} best_passed={best[0]}", flush=True)
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint["state"])
    return model.eval().requires_grad_(False), {"epoch": checkpoint["epoch"], "history": history,
                                               "domains": checkpoint["validation"], "passed": best[0]}


def motion_bags(rows, base, args, device, indices=None):
    inputs = [read_windows(row, args.frames, args.clips, args.fps) for row in rows]
    motion, velocity = (torch.stack(items) for items in zip(*inputs))
    if indices is not None:
        motion, velocity = motion[:, indices], velocity[:, indices]
    with torch.no_grad():
        return reconstruct_clips(base, motion.flatten(0, 1).to(device), velocity.flatten(0, 1).to(device),
                                 args.baseline_window).reshape_as(motion)


def probe_logits(probe, features, batch, clips):
    if probe.kind == "temporal":
        inputs = F.avg_pool1d(features.transpose(1, 2), 4, 4).transpose(1, 2)
    else:
        inputs = summarize_motion(features)
    return probe(inputs.reshape(batch, clips, *inputs.shape[1:]))


def transfer_batch(model, baseline, source, target):
    clips = baseline.shape[1]
    return model.apply_to_baseline(baseline.flatten(0, 1), source.repeat_interleave(clips),
                                   target.repeat_interleave(clips))


@torch.no_grad()
def check_transfer(model, probes, extractor, bags, rows):
    results = {name: [] for name in probes}
    angle_sums = Counter()
    frame_count = 0
    for baseline, source in bags:
        batch, clips = baseline.shape[:2]
        original = extractor(baseline.flatten(0, 1))
        baseline_prob = {name: probe_logits(probe, original, batch, clips).softmax(1) for name, probe in probes.items()}
        base_matrix = rotation_6d_to_matrix(baseline.flatten(0, 1))
        for offset in (1, 2):
            target = (source + offset) % CLASSES
            moved = transfer_batch(model, baseline, source, target)
            if not torch.isfinite(moved).all():
                raise ValueError("Adapter produced nonfinite motion")
            features = extractor(moved)
            angle = angular_error_degrees(rotation_6d_to_matrix(moved), base_matrix)
            frame_count += angle.shape[0] * angle.shape[1]
            for name in model.adapters:
                ids = getattr(model.baseline, name + "_outputs")
                angle_sums[name] += angle.index_select(2, ids).mean(2).sum().item()
            for name, probe in probes.items():
                before = baseline_prob[name]
                after = probe_logits(probe, features, batch, clips).softmax(1)
                results[name].append((target.cpu(), before.cpu(), after.cpu()))
    summary = {}
    for name, samples in results.items():
        target, before, after = (torch.cat(items) for items in zip(*samples))
        gain = (after - before).gather(1, target[:, None]).squeeze(1)
        summary[name] = {"unchanged": metrics(before.argmax(1), target), "conditioned": metrics(after.argmax(1), target),
                         "mean_target_probability_gain": {label: float(gain[target == i].mean()) for i, label in enumerate(TAXONOMY)}}
    return {"recordings": len(rows), "comparisons": len(rows) * 2, "probes": summary,
            "mean_local_change_degrees": {name: value / frame_count for name, value in angle_sums.items()}}


def train_adapters(base, probes, extractor, train_rows, val_rows, args, device):
    torch.manual_seed(7120)
    model = ConditionedMotion(base, classes=CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.adapters.parameters(), lr=0.001)
    truth = labels(train_rows)
    weights = 1.0 / truth.bincount(minlength=CLASSES)[truth]
    validation = [(motion_bags(val_rows[start:start + 4], base, args, device), labels(val_rows[start:start + 4]).to(device))
                  for start in range(0, len(val_rows), 4)]
    best, history = -float("inf"), []
    for epoch in range(1, args.adapter_epochs + 1):
        rng = torch.Generator().manual_seed(9300 + epoch)
        drawn = torch.multinomial(weights, args.adapter_draws, replacement=True, generator=rng)
        for batch_indices in drawn.split(6):
            rows = [train_rows[i] for i in batch_indices]
            indices = torch.randperm(args.clips, generator=rng)[:4]
            baseline = motion_bags(rows, base, args, device, indices)
            source = labels(rows).to(device)
            target = (source + torch.randint(1, CLASSES, source.shape, generator=rng).to(device)) % CLASSES
            optimizer.zero_grad(set_to_none=True)
            moved = transfer_batch(model, baseline, source, target)
            features = extractor(moved)
            guidance = F.cross_entropy(probe_logits(probes["temporal"], features, len(source), len(indices)), target)
            original = baseline.flatten(0, 1)
            delta = moved - original
            # Preserve the source's local pose and short-term movement across all five parts.
            position = delta.square().mean()
            dynamics = (delta[:, 1:] - delta[:, :-1]).square().mean()
            loss = guidance + 35 * position + 80 * dynamics
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite adapter loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.adapters.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        validation_result = check_transfer(model, probes, extractor, validation, val_rows)
        guide_gain = validation_result["probes"]["temporal"]["mean_target_probability_gain"]
        max_delta = max(validation_result["mean_local_change_degrees"].values())
        selection = sum(guide_gain.values()) / CLASSES - 0.015 * max_delta
        history.append({"epoch": epoch, "selection": selection, "validation": validation_result})
        write_report(args.run_dir / "adapter_history.json", history)
        payload = {"phase": "three_class_beats_motion_pilot", "epoch": epoch, "adapters": model.adapters.state_dict(),
                   "taxonomy": TAXONOMY, "official_ids": OFFICIAL_IDS, "classes": CLASSES,
                   "baseline_path": str(args.baseline.resolve()), "baseline_sha256": args.baseline_sha256,
                   "baseline_reconstruction": "hann_overlap", "label_root": str(args.labels.resolve()),
                   "label_sha256": args.label_sha256, "context_windows": args.frames // args.baseline_window,
                   "limit": model.limit, "scripted_only": True, "smoke_run": False,
                   "conditioning": "verified explicit three-class emotion IDs"}
        save_checkpoint(payload, args.run_dir / "last.pt")
        if selection > best:
            best = selection
            save_checkpoint(payload, args.run_dir / "best.pt")
        audit = validation_result["probes"]["summary"]
        print(f"adapter epoch={epoch}/{args.adapter_epochs} max_change={max_delta:.2f}deg "
              f"audit_target_accuracy={audit['conditioned']['balanced_accuracy']:.3f}", flush=True)
    selected = max(history, key=lambda row: row["selection"])
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/limb_reconstruction/last.pt"))
    parser.add_argument("--labels", type=Path, default=Path("manifests/emotion_audit"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--coverage", action="store_true", help="Balance training speakers/scripts and motion activity")
    parser.add_argument("--recovered", type=Path, help="Verified training-only recovery index")
    parser.add_argument("--probes-only", action="store_true", help="Stop after re-evaluating both probes")
    args = parser.parse_args()
    if (args.coverage or args.recovered) and not args.probes_only:
        parser.error("Use --probes-only when evaluating revised training data")
    args.frames, args.clips, args.batch_size, args.extract_batch = 128, 12, 24, 8
    args.probe_epochs, args.adapter_epochs, args.adapter_draws = 30, 8, 144
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if any(args.run_dir.iterdir()):
        parser.error("Use an empty output directory")
    device = torch.device(args.device)
    torch.set_num_threads(3)
    base, frozen = load_baseline(args.baseline, device)
    motion = frozen["config"]["motion"]
    args.fps, args.baseline_window = motion["target_fps"], motion["window_frames"]
    if args.frames % args.baseline_window:
        raise ValueError("Pilot clip length must be divisible by the baseline window")
    datasets = [VerifiedMotionDataset(frozen["cache_root"], split, args.labels, args.frames, args.frames)
                for split in ("beat_train", "beat_validation")]
    require_disjoint(*datasets)
    train, validation = (scripted_rows(dataset) for dataset in datasets)
    keep, excluded_prompts = prompt_indices(train, validation)
    strict_train = [train[i] for i in keep]
    args.recovered_index_sha256 = None
    if args.recovered:
        strict_train = add_recovered_rows(strict_train, train, validation, args.recovered)
        args.recovered_index_sha256 = file_hash(args.recovered)
    train_rows, val_rows = pilot_rows(strict_train), pilot_rows(validation)
    args.baseline_sha256 = file_hash(args.baseline)
    args.label_sha256 = {name: dataset.label_index_sha256 for name, dataset in zip(("train", "validation"), datasets)}
    report = {"taxonomy": TAXONOMY, "official_ids": OFFICIAL_IDS, "validation_gate": PROBE_GATE,
              "gate_scope": "both probes on both original and reconstructed motion, including every class",
              "chance_balanced_accuracy": 1 / CLASSES, "frames": args.frames, "clips_per_recording": args.clips,
              "validation_prompts_excluded_from_probe_and_adapter_training": excluded_prompts,
              "pretrained_baseline_split": "original speaker-held-out Stage 1 checkpoint; prompts may recur in its training",
              "baseline_sha256": args.baseline_sha256, "label_sha256": args.label_sha256,
              "training_recordings": dict(Counter(row["emotion"] for row in train_rows)),
              "training_coverage": args.coverage, "recovered_index_sha256": args.recovered_index_sha256,
              "training_candidate_clips_per_recording": COVERAGE_REGIONS * COVERAGE_STRATA if args.coverage else args.clips,
              "training_sampled_clips_per_recording": args.clips * 3 // 4,
              "training_sadness_scripts": dict(Counter(f"{row['prompt_start']}-{row['prompt_end']}"
                                                       for row in train_rows if row["emotion"] == "sadness")),
              "validation_recordings": dict(Counter(row["emotion"] for row in val_rows)),
              "test_evaluated": False, "status": "training_probes"}
    report_path = args.run_dir / "pilot_report.json"
    write_report(args.run_dir / "protocol.json", report)
    write_report(report_path, report)
    print(f"training {len(train_rows)} recordings; validation {len(val_rows)}; gate={PROBE_GATE}", flush=True)
    skeleton = json.loads((PROJECT_ROOT / frozen["config"]["skeleton"]).read_text(encoding="utf-8"))
    extractor = MotionFeatures(skeleton, args.fps).to(device)
    if args.coverage:
        train_args = argparse.Namespace(**vars(args))
        train_args.clips = COVERAGE_REGIONS * COVERAGE_STRATA
        train_features = extract(train_rows, extractor, base, train_args, device, args.fps, "train", include_activity=True)
    else:
        train_features = extract(train_rows, extractor, base, args, device, args.fps, "train")
    validation_features = extract(val_rows, extractor, base, args, device, args.fps, "validation")
    probes, report["probes"] = {}, {}
    for kind in ("temporal", "summary"):
        probes[kind], report["probes"][kind] = fit_probe(kind, train_features, validation_features, train_rows, val_rows, args, device)
        write_report(report_path, report)
    del train_features, validation_features
    report["probe_gate_passed"] = all(probe["passed"] for probe in report["probes"].values())
    if report["probe_gate_passed"] and not args.probes_only:
        report["status"] = "training_adapters"
        write_report(report_path, report)
        print("Both probes passed. Starting limb adapters.", flush=True)
        report["selected_adapter"] = train_adapters(base, probes, extractor, train_rows, val_rows, args, device)
        report["status"] = "adapters_trained"
    elif not report["probe_gate_passed"]:
        report["status"] = "validation_gate_failed"
        print("Probe gate failed. No adapters trained.", flush=True)
    else:
        report["status"] = "validation_passed_probes_only"
    write_report(report_path, report)


if __name__ == "__main__":
    main()
