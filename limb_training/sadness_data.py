"""Improve coverage of recorded motion without changing BEAT emotion labels."""

from collections import Counter

import torch


def coverage_weights(rows, taxonomy):
    """Balance classes, people within each class, and scripts within each person."""
    keys = [(row["emotion"], row["speaker_id"], row["prompt_start"], row["prompt_end"]) for row in rows]
    pairs = Counter(keys)
    scripts = Counter((emotion, speaker) for emotion, speaker, _, _ in pairs)
    speakers = Counter(emotion for emotion, _ in scripts)
    if set(speakers) != set(taxonomy):
        raise ValueError("Training cohort is missing a class")
    return torch.tensor([1 / (len(taxonomy) * speakers[e] * scripts[e, s] * pairs[e, s, a, b])
                         for e, s, a, b in keys], dtype=torch.float64)


def activity_candidate_indices(activity, regions, strata):
    """Order candidates by movement within each chronological region of a recording."""
    if activity.ndim != 2 or activity.shape[1] != regions * strata or not torch.isfinite(activity).all():
        raise ValueError("Expected finite activity for every recording candidate")
    return activity.reshape(-1, regions, strata).argsort(dim=2, stable=True) + (
        torch.arange(regions, device=activity.device).view(1, -1, 1) * strata)


def choose_clips(values, ordered, rng):
    """Select one clip per time region with equal coverage of the activity ranks."""
    batch, regions, strata = ordered.shape
    if regions % strata != 0 or values.shape[:2] != (batch, regions * strata):
        raise ValueError("Clip pool and coverage grid do not agree")
    ranks = torch.rand((batch, regions), generator=rng).argsort(dim=1) % strata
    selected = ordered.gather(2, ranks.unsqueeze(-1)).squeeze(-1)
    return values[torch.arange(batch).unsqueeze(1), selected]
