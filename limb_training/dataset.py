from bisect import bisect_right
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from limb_training.config import read_jsonl, file_hash


class CachedMotionDataset(Dataset):
    """Two-recording mmap LRU; materialize only one requested motion window."""
    def __init__(self, cache_root, split, window=64, stride=64, allow_partial=False):
        self.root = Path(cache_root)
        if window < 2 or stride < 1:
            raise ValueError("Invalid window/stride")
        self.window, self.stride = window, stride
        report = json.loads((self.root / (split + ".report.json")).read_text())
        if not report["complete"] or (not allow_partial and not report["full_split"]):
            raise ValueError("Incomplete/debug cache; explicitly allow partial caches for smoke checks")
        index = self.root / (split + ".jsonl")
        if file_hash(index) != report["index_sha256"]:
            raise ValueError("Cache index changed since preparation")
        self.rows = read_jsonl(index)
        if len(self.rows) != report["prepared_records"]:
            raise ValueError("Cache index count mismatch")
        self.ends, count = [], 0
        for row in self.rows:
            meta = json.loads((Path(row["cache_directory"]) / "metadata.json").read_text())
            if meta["recipe_id"] != row["recipe_id"] or meta["frames"] != row["cache_frames"]:
                raise ValueError("Stale/overwritten cache")
            count += max(0, (row["cache_frames"] - window) // stride + 1)
            self.ends.append(count)
        if not count:
            raise ValueError("No complete motion windows")
        self.cache = OrderedDict()

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        recording = bisect_right(self.ends, index)
        previous = self.ends[recording - 1] if recording else 0
        start = (index - previous) * self.stride
        return recording, start

    def __getitem__(self, index):
        recording, start = self.locate(index)
        if recording not in self.cache:
            directory = Path(self.rows[recording]["cache_directory"])
            arrays = {name: np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                      for name in ("rotations_6d", "root_translation", "root_velocity", "offsets")}
            self.cache[recording] = arrays
            while len(self.cache) > 2:
                _, expired = self.cache.popitem(last=False)
                for array in expired.values():
                    array._mmap.close()
        self.cache.move_to_end(recording)
        arrays = self.cache[recording]
        stop = start + self.window
        return {"motion": torch.from_numpy(arrays["rotations_6d"][start:stop].copy()),
                "root_translation": torch.from_numpy(arrays["root_translation"][start:stop].copy()),
                "root_velocity": torch.from_numpy(arrays["root_velocity"][start:stop].copy()),
                "offsets": torch.from_numpy(arrays["offsets"].copy()),
                "recording": recording, "start_frame": start}

    def close(self):
        for arrays in self.cache.values():
            for array in arrays.values():
                array._mmap.close()
        self.cache.clear()


def load_stats(root):
    root = Path(root)
    provenance = json.loads((root / "train_stats.json").read_text())
    report = json.loads((root / "beat_train.report.json").read_text())
    if provenance["fit_split"] != "beat_train" or provenance["train_manifest_sha256"] != report["manifest_sha256"]:
        raise ValueError("Normalization provenance does not match training split")
    rows = read_jsonl(root / "beat_train.jsonl")
    if provenance["training_cache_recipe_ids"] != [r["recipe_id"] for r in rows]:
        raise ValueError("Normalization statistics refer to different cache recipes")
    with np.load(root / "train_stats.npz", allow_pickle=False) as values:
        return {name: values[name].copy() for name in values.files}
