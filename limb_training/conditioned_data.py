"""Motion windows bound to the verified BEAT annotations for their speaker split."""

import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from limb_training.config import file_hash, read_jsonl
from limb_training.dataset import CachedMotionDataset
from preprocessing.verify_emotion_annotations import EMOTIONS, filename_emotion


class VerifiedMotionDataset(CachedMotionDataset):
    """Filter a frozen motion split without changing its cache or statistics."""

    def __init__(self, cache_root, split, label_root, window=64, stride=64):
        if split not in {"beat_train", "beat_validation", "beat_test"}:
            raise ValueError(f"Verified emotion labels are only available for BEAT: {split}")
        super().__init__(cache_root, split, window, stride)

        directory = Path(label_root)
        if directory.name == "emotion_ready":
            audit_root = directory.parent
        else:
            audit_root = directory
            directory = audit_root / "emotion_ready"
        index = directory / f"{split}.jsonl"
        report = json.loads((audit_root / "annotation_report.json").read_text(encoding="utf-8"))
        coverage = report["cache_coverage"][split]
        self.label_index_sha256 = file_hash(index)
        if self.label_index_sha256 != coverage["annotated_index_sha256"]:
            raise ValueError(f"{split}: annotation index differs from the audited index")
        if coverage["valid_cached_recordings"] != len(self.rows):
            raise ValueError(f"{split}: audited cache membership count differs from the frozen split")

        audited_rows = read_jsonl(index)
        by_recording = {row["recording_id"]: row for row in audited_rows}
        if len(by_recording) != len(audited_rows) or len(audited_rows) != coverage["verified_recordings"]:
            raise ValueError(f"{split}: annotation index has duplicates or an unexpected recording count")
        frozen_ids = {row["recording_id"] for row in self.rows}
        if len(frozen_ids) != len(self.rows) or not by_recording.keys() <= frozen_ids:
            raise ValueError(f"{split}: annotation index does not belong to the frozen split")

        rows, ends, class_ids, counts = [], [], [], []
        total = 0
        for frozen in self.rows:
            annotation = by_recording.get(frozen["recording_id"])
            if annotation is None:
                continue
            if any(annotation.get(key) != value for key, value in frozen.items()
                   if key not in {"emotion", "emotion_label_source"}):
                raise ValueError(f"{split}: annotated cache metadata changed for {frozen['recording_id']}")
            emotion = annotation.get("emotion_id")
            provenance = annotation.get("emotion_annotation_sha256", "")
            if (type(emotion) is not int or not 0 <= emotion < len(EMOTIONS)
                    or annotation.get("emotion") != EMOTIONS[emotion]
                    or annotation.get("emotion_annotation_status") != "official_csv_and_documented_filename_agree"
                    or not annotation.get("emotion_label_source")
                    or not isinstance(provenance, str) or re.fullmatch(r"[0-9a-f]{64}", provenance) is None):
                raise ValueError(f"{split}: invalid verified label for {frozen['recording_id']}")
            count = max(0, (frozen["cache_frames"] - window) // stride + 1)
            total += count
            rows.append(annotation)
            ends.append(total)
            class_ids.append(emotion)
            counts.append(count)
        if not total:
            raise ValueError(f"{split}: verified recordings have no complete motion windows")
        self.rows, self.ends = rows, ends
        self.labels = np.repeat(np.asarray(class_ids, dtype=np.int64), counts)

    def __getitem__(self, index):
        batch = super().__getitem__(index)
        batch["emotion"] = int(self.labels[index])
        return batch


def scripted_indices(dataset):
    """Return source window indices for BEAT English scripted speech."""
    if len(dataset.rows) != len(dataset.ends):
        raise ValueError("Recording and motion window indices differ in length")
    blocks = []
    start = 0
    for row, end in zip(dataset.rows, dataset.ends):
        stem = Path(row["motion_path"]).stem
        match = re.fullmatch(r"([0-9]+)_([^_]+)_([01])_([0-9]+)_([0-9]+)", stem)
        if (row.get("dataset") != "BEAT" or match is None
                or match[1] != row["speaker_id"] or Path(row["audio_path"]).stem != stem
                or row["recording_id"] != f"{match[1]}/{stem}"
                or filename_emotion(stem) != row["emotion_id"]):
            raise ValueError(f"Invalid English BEAT recording identity: {row['recording_id']}")
        if match[3] == "0" and end > start:
            blocks.append(np.arange(start, end, dtype=np.int64))
        start = end
    if not blocks:
        raise ValueError("The dataset contains no complete English BEAT scripted windows")
    return np.concatenate(blocks)


def balanced_sampler(dataset, samples, seed, *, scripted_only=False):
    """Draw equally from the available classes in expectation, with replacement."""
    if samples < 1:
        raise ValueError("Sample count must be positive")
    if scripted_only:
        eligible = scripted_indices(dataset)
        classes = dataset.labels[eligible]
        counts = np.bincount(classes, minlength=len(EMOTIONS))
        weights = np.zeros(len(dataset), dtype=np.float64)
        weights[eligible] = 1.0 / counts[classes]
    else:
        counts = np.bincount(dataset.labels, minlength=len(EMOTIONS))
        weights = 1.0 / counts[dataset.labels]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, samples, replacement=True, generator=generator)


def stratified_indices(dataset, per_emotion, seed, *, scripted_only=False):
    """Choose a deterministic cap of distinct windows from each emotion class."""
    if per_emotion < 1:
        raise ValueError("Per-emotion count must be positive")
    random = np.random.default_rng(seed)
    selected = []
    eligible = scripted_indices(dataset) if scripted_only else np.arange(len(dataset))
    for emotion in range(len(EMOTIONS)):
        available = eligible[dataset.labels[eligible] == emotion]
        selected.extend(random.choice(available, min(per_emotion, len(available)), replace=False).tolist())
    random.shuffle(selected)
    return selected
