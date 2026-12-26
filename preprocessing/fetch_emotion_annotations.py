"""Download only matching small emotion CSVs from the BEAT authors' linked mirror."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

from limb_training.config import read_jsonl, file_hash


def fetch_one(row, revision, directory):
    relative = row["recording_id"] + ".csv"
    path = directory / relative
    url = f"https://huggingface.co/datasets/H-Liu1997/BEAT/resolve/{revision}/beat_english_v0.2.1/beat_english_v0.2.1/{relative}"
    path.parent.mkdir(parents=True, exist_ok=True)
    error = None
    for attempt in range(3):
        try:
            if not path.exists():
                request = urllib.request.Request(url, headers={"User-Agent": "emo-anim-annotation-audit"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    data = response.read(1024 * 1024 + 1)
                if len(data) > 1024 * 1024 or not data.strip():
                    raise ValueError("Annotation empty or unexpectedly large")
                temporary = path.with_suffix(".tmp")
                temporary.write_bytes(data)
                temporary.replace(path)
            return {"recording_id": row["recording_id"], "url": url, "path": str(path.resolve()), "sha256": file_hash(path)}
        except (OSError, ValueError) as caught:
            error = str(caught)
            if isinstance(caught, urllib.error.HTTPError) and caught.code == 404:
                break
            time.sleep(attempt + 1)
    return {"recording_id": row["recording_id"], "url": url, "error": error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=Path("manifests/emotion_audit"))
    args = parser.parse_args()
    root = args.audit_root
    revision = json.loads((root / "mirror_revision.json").read_text())["sha"]
    records = [row for row in read_jsonl(Path("manifests/paired_recordings.jsonl")) if row["dataset"] == "BEAT"]
    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch_one, row, revision, root / "official_csv" / revision) for row in records]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 100 == 0:
                print(f"emotion CSVs fetched: {len(results)}/{len(records)}", flush=True)
    results.sort(key=lambda row: row["recording_id"])
    (root / "downloads.json").write_text(json.dumps({"mirror_revision": revision, "files": results}, indent=2), encoding="utf-8")
    print(json.dumps({"requested": len(records), "downloaded": sum("sha256" in row for row in results),
                      "errors": [row for row in results if "error" in row]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
