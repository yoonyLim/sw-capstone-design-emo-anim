import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_config(path="configs/limb_setup.json"):
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    config = json.loads(path.read_text(encoding="utf-8"))
    config["project_root"] = str(PROJECT_ROOT)
    return config


def resolve(config, key):
    path = Path(config[key])
    return path if path.is_absolute() else Path(config["project_root"]) / path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
