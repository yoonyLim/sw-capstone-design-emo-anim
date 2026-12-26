import argparse
import json
from pathlib import Path
from preprocessing.skeleton import read_bvh_header, body_parts
from project_env import get_path


def main():
    parser = argparse.ArgumentParser(description="Create the BEAT reference skeleton and inspect dataset compatibility")
    parser.add_argument("--reference", type=Path, default=get_path("EMO_ANIM_SAMPLE_BVH"))
    parser.add_argument("--beat-root", type=Path, default=get_path("BEAT_MOTION_ROOT"))
    parser.add_argument("--zeggs-root", type=Path, default=get_path("ZEGGS_ROOT", "D:/Capstone_Project/ZEGGS/raw/clean"))
    parser.add_argument("--output", type=Path, default=Path("assets/skeletons"))
    parser.add_argument("--report", type=Path, default=Path("manifests/skeleton_inspection.json"))
    parser.add_argument("--limit", type=int, default=0, help="0 scans every BVH; otherwise samples first N per dataset")
    args = parser.parse_args()
    if args.reference is None:
        parser.error("Set EMO_ANIM_SAMPLE_BVH or provide --reference")
    reference = read_bvh_header(args.reference)
    skeleton = reference["skeleton"]
    skeleton.update({"source_bvh": reference["path"], "dataset": "BEAT",
                     "units": "source units; conversion scale must be supplied explicitly",
                     "coordinate_system": "source BVH axes; retained without conversion"})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "beat_skeleton.json").write_text(json.dumps(skeleton, indent=2), encoding="utf-8")
    parts = body_parts(skeleton)
    (args.output / "body_parts.json").write_text(json.dumps(parts, indent=2), encoding="utf-8")
    report = {"reference": reference["path"], "scope": "all" if not args.limit else f"first {args.limit} per dataset", "datasets": {}}
    for name, root in (("BEAT", args.beat_root), ("ZEGGS", args.zeggs_root)):
        if root is None or not root.exists():
            report["datasets"][name] = {"error": "root missing"}
            continue
        paths = sorted(root.rglob("*.bvh"))
        scanned = paths if not args.limit else paths[:args.limit]
        variants, failures = {}, []
        for path in scanned:
            try:
                header = read_bvh_header(path)
                current = header["skeleton"]
                key = current["topology_signature"]
                variant = variants.setdefault(key, {"files": 0, "example": str(path),
                    "joints": len(current["joints"]), "fps": header["fps"],
                    "fps_counts": {},
                    "matches_reference_topology": key == skeleton["topology_signature"],
                    "offset_variants": set()})
                variant["files"] += 1
                fps_key = str(round(header["fps"], 3))
                variant["fps_counts"][fps_key] = variant["fps_counts"].get(fps_key, 0) + 1
                variant["offset_variants"].add(current["skeleton_signature"])
            except Exception as error:
                failures.append({"path": str(path), "error": str(error)})
        for variant in variants.values():
            variant["offset_variants"] = len(variant["offset_variants"])
        report["datasets"][name] = {"available": len(paths), "inspected": len(scanned),
                                   "variants": variants, "failures": failures}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Output joints by part:", {name: len(part["output_indices"]) for name, part in parts["parts"].items()})
    if any(d.get("failures") or d.get("error") for d in report["datasets"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
