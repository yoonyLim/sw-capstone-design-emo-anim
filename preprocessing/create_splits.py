"""Deterministic speaker-held-out BEAT and recording-held-out ZEGGS splits."""
import argparse
import json
from pathlib import Path
import random


def split_records(records, seed=2026, validation_speakers=None, test_speakers=None):
    rng = random.Random(seed)
    speakers = sorted({r["speaker_id"] for r in records if r["dataset"] == "BEAT"})
    if len(speakers) < 3:
        raise ValueError("Need at least three BEAT speakers for disjoint train/validation/test")
    if (validation_speakers is None) != (test_speakers is None):
        raise ValueError("Supply both validation and test speakers, or neither")
    if validation_speakers is None:
        rng.shuffle(speakers)
        count = max(1, len(speakers) // 10)
        validation_speakers, test_speakers = speakers[:count], speakers[count:2 * count]
    val, test = set(validation_speakers), set(test_speakers)
    if not val or not test or val & test or not (val | test) <= set(speakers) or not set(speakers) - val - test:
        raise ValueError("Invalid/overlapping/unknown speaker split")
    groups = {}
    for row in records:
        if row["dataset"] == "ZEGGS":
            groups.setdefault(row["style"], set()).add(row["source_group"])
    external_dev = set()
    for style in sorted(groups):
        ids = sorted(groups[style])
        rng.shuffle(ids)
        if len(ids) >= 2:
            external_dev.update(ids[:max(1, round(len(ids) * 0.2))])
    splits = {name: [] for name in ("beat_train", "beat_validation", "beat_test", "zeggs_development", "zeggs_test")}
    for row in records:
        if row["dataset"] == "BEAT":
            name = "beat_validation" if row["speaker_id"] in val else "beat_test" if row["speaker_id"] in test else "beat_train"
        elif row["dataset"] == "ZEGGS":
            name = "zeggs_development" if row["source_group"] in external_dev else "zeggs_test"
        else:
            raise ValueError(f"Unknown dataset: {row['dataset']}")
        splits[name].append(row)
    seen = {}
    for name, rows in splits.items():
        for row in rows:
            group = row["source_group"]
            if group in seen and seen[group] != name:
                raise ValueError(f"Recording leakage: {group}")
            seen[group] = name
    if any(not rows for rows in splits.values()):
        raise ValueError("Every split must contain records")
    return splits, {"seed": seed, "validation_speakers": sorted(val), "test_speakers": sorted(test)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/paired_recordings.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("manifests/splits"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--validation-speakers", nargs="+")
    parser.add_argument("--test-speakers", nargs="+")
    args = parser.parse_args()
    all_records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    quarantined = [r for r in all_records if not r.get("pair_duration_check_passed", False)]
    records = [r for r in all_records if r.get("pair_duration_check_passed", False)]
    identities = [(r["dataset"], r["variant_id"]) for r in records]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate recording variants in manifest")
    splits, summary = split_records(records, args.seed, args.validation_speakers, args.test_speakers)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "alignment_review.jsonl").write_text("".join(json.dumps(r) + "\n" for r in quarantined), encoding="utf-8")
    for name, rows in splits.items():
        (args.output / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary["counts"] = {name: {"variants": len(rows), "recordings": len({r["source_group"] for r in rows})} for name, rows in splits.items()}
    summary["quarantined_pairs"] = len(quarantined)
    summary["policy"] = "BEAT split by speaker; ZEGGS by source recording, with mirrored variants grouped. ZEGGS is external evaluation only. These are project splits, not paper benchmark splits."
    (args.output / "split_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
