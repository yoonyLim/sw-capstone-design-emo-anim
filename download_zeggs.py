"""Download and verify the official ZEGGS archive without modifying BEAT."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import time
import urllib.request
from datetime import datetime, timezone

ROOT = Path(r"D:\Capstone_Project\ZEGGS")
REVISION = "4992d9ab5e28bc4bb13219a598906562f5786448"
REPO = "ubisoft/ubisoft-laforge-ZeroEGGS"
RAW = f"https://raw.githubusercontent.com/{REPO}/{REVISION}"
MEDIA = f"https://media.githubusercontent.com/media/{REPO}/{REVISION}/data"
ARCHIVES = ROOT / "archives"
PROVENANCE = ROOT / "provenance"
CHUNK = 16 * 1024 * 1024


def fetch(url, headers=None):
    request = urllib.request.Request(url, headers={"User-Agent": "emo-anim-dataset-download", **(headers or {})})
    return urllib.request.urlopen(request, timeout=90)


def download(name):
    with fetch(f"{RAW}/data/{name}") as response:
        pointer = response.read().decode()
    fields = dict(line.split(" ", 1) for line in pointer.splitlines())
    size = int(fields["size"])
    expected = fields["oid"].split(":", 1)[1]
    (PROVENANCE / f"{name}.lfs.txt").write_text(pointer, encoding="utf-8")
    target = ARCHIVES / name
    partial = ARCHIVES / f"{name}.part"
    if not target.exists() or target.stat().st_size != size:
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            raise RuntimeError(f"Partial file exceeds expected size: {partial}")
        while offset < size:
            end = min(offset + CHUNK, size) - 1
            for attempt in range(5):
                try:
                    with fetch(f"{MEDIA}/{name}", {"Range": f"bytes={offset}-{end}"}) as response:
                        if response.status != 206:
                            raise RuntimeError(f"Expected range response, got {response.status}")
                        if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                            raise RuntimeError("Unexpected Content-Range")
                        block = response.read()
                    if len(block) != end - offset + 1:
                        raise RuntimeError("Incomplete download block")
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(2 * (attempt + 1))
            with partial.open("ab") as handle:
                handle.write(block)
            offset = end + 1
            if offset % (128 * 1024 * 1024) == 0 or offset == size:
                print(f"{name}: {offset / size:.0%}", flush=True)
        partial.replace(target)
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch: {name}")
    print(f"SHA-256 verified: {name}", flush=True)
    return {"name": name, "bytes": size, "sha256": actual, "url": f"{MEDIA}/{name}"}


def main():
    for directory in (ARCHIVES, PROVENANCE, ROOT / "raw"):
        directory.mkdir(parents=True, exist_ok=True)
    for source in ("README.md", "License.md", "data/info.csv", "data/info_Short.csv"):
        with fetch(f"{RAW}/{source}") as response:
            (PROVENANCE / Path(source).name).write_bytes(response.read())
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(download, ("Zeggs_data.z01", "Zeggs_data.z02", "Zeggs_data.zip")))
    record = {
        "dataset": "ZEGGS", "repository": f"https://github.com/{REPO}",
        "commit": REVISION, "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "paper_doi": "10.1111/cgf.14734", "archives": results,
    }
    (PROVENANCE / "download_manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    with (PROVENANCE / "archive_sha256.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=("name", "bytes", "sha256", "url"))
        writer.writeheader()
        writer.writerows(results)
    seven_zip = r"C:\Program Files\7-Zip\7z.exe"
    archive = str(ARCHIVES / "Zeggs_data.zip")
    subprocess.run([seven_zip, "t", archive, "-bsp0", "-bso1"], check=True)
    subprocess.run([seven_zip, "x", archive, f"-o{ROOT / 'raw'}", "-aos", "-bsp0", "-bso1"], check=True)
    print("DOWNLOAD AND EXTRACTION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
