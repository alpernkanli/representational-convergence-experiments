"""Small cluster-stability helpers inspired by multidimensional feature work."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def jaccard(a: Iterable[int], b: Iterable[int]) -> float:
    """Jaccard similarity between two clusters."""

    set_a = set(a)
    set_b = set(b)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / max(len(set_a | set_b), 1)


def best_jaccard_matches(
    reference: list[Iterable[int]],
    candidates: list[Iterable[int]],
) -> np.ndarray:
    """For each reference cluster, report the best candidate Jaccard score."""

    scores = []
    for ref in reference:
        scores.append(max((jaccard(ref, cand) for cand in candidates), default=0.0))
    return np.asarray(scores, dtype=np.float64)
