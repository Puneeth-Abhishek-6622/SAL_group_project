"""Seeded sample sets and train/dev/test fold assignments (paper Sec. 4).

A sample set is a list of items: utterances (frame span) or segments (phone/word span).
Each set gets `num_splits` random fold assignments (stratified by label for phone/word spans).
Item i is in train when fold < 8,
dev when fold == 8, and test when fold == 9. For the frame span, folds are assigned per
utterance, so frames from one utterance never appear in both train and test.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .alignments import Segment

DEV_FOLD = 8
TEST_FOLD = 9


def sample_utterances(utt_ids: list[str], n: int, rng: np.random.Generator) -> list[str]:
    return sorted(rng.choice(sorted(utt_ids), size=n, replace=False).tolist())


def sample_per_class(segments: list[Segment], classes: list[str], cap: int,
                     rng: np.random.Generator) -> list[Segment]:
    """Up to `cap` random instances of every class in `classes`."""
    by_class: dict[str, list[Segment]] = defaultdict(list)
    for s in segments:
        by_class[s.label].append(s)
    chosen = []
    for c in classes:
        pool = by_class[c]
        idx = rng.choice(len(pool), size=min(cap, len(pool)), replace=False)
        chosen.extend(pool[i] for i in sorted(idx))
    return chosen


def assign_folds(n_items: int, num_folds: int, rng: np.random.Generator,
                 labels: list[str] | None = None) -> np.ndarray:
    """Random, near-equal folds. With labels, folds are stratified (as in the reference code):
    each class is shuffled and dealt round-robin from a random starting fold, so every class
    is spread evenly over the folds."""
    folds = np.empty(n_items, dtype=np.int64)
    if labels is None:
        folds[rng.permutation(n_items)] = np.arange(n_items) % num_folds
        return folds
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        by_class[lab].append(i)
    for lab in sorted(by_class):
        idx = rng.permutation(by_class[lab])
        folds[idx] = (rng.integers(num_folds) + np.arange(len(idx))) % num_folds
    return folds
