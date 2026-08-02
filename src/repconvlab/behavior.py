"""Functional / behavioral equivalence metrics.

These operationalize the distinction in AGENTS.md between functional and
mechanistic equivalence by asking: do two spaces yield the same *retrieval
behavior* on a set of queries, regardless of their underlying geometry?
"""

from __future__ import annotations

import numpy as np

from .metrics import _knn_indices, _row_normalize


def topk_retrieval_overlap(
    queries_x: np.ndarray,
    bank_x: np.ndarray,
    queries_y: np.ndarray,
    bank_y: np.ndarray,
    *,
    k: int = 10,
) -> float:
    """Mean fraction of top-k retrieval results shared across two spaces.

    The two spaces may have different dimensions. Both query sets must be
    paired (same index, same conceptual query) and both banks must be paired.
    """

    if queries_x.shape[0] != queries_y.shape[0]:
        raise ValueError("queries_x and queries_y must share row count")
    if bank_x.shape[0] != bank_y.shape[0]:
        raise ValueError("bank_x and bank_y must share row count")
    if not 0 < k <= bank_x.shape[0]:
        raise ValueError("k must satisfy 0 < k <= bank size")

    top_x = _topk_indices(queries_x, bank_x, k=k)
    top_y = _topk_indices(queries_y, bank_y, k=k)

    overlaps = [
        len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(top_x, top_y)
    ]
    return float(np.mean(overlaps))


def retrieval_rank_agreement(
    queries_x: np.ndarray,
    bank_x: np.ndarray,
    queries_y: np.ndarray,
    bank_y: np.ndarray,
    *,
    k: int = 50,
) -> float:
    """Spearman-style rank correlation between the top-k retrieval orderings.

    For each query, computes the rank correlation between the two spaces'
    rankings of the top-k union of candidates, then averages. 1.0 means the
    two spaces agree on the *order* of relevant items, not just the set.
    """

    if queries_x.shape[0] != queries_y.shape[0]:
        raise ValueError("queries_x and queries_y must share row count")
    if bank_x.shape[0] != bank_y.shape[0]:
        raise ValueError("bank_x and bank_y must share row count")
    if not 0 < k <= bank_x.shape[0]:
        raise ValueError("k must satisfy 0 < k <= bank size")

    sims_x = _row_normalize(queries_x) @ _row_normalize(bank_x).T
    sims_y = _row_normalize(queries_y) @ _row_normalize(bank_y).T

    correlations = []
    for i in range(queries_x.shape[0]):
        idx_x = np.argpartition(-sims_x[i], k - 1)[:k]
        idx_y = np.argpartition(-sims_y[i], k - 1)[:k]
        union = np.union1d(idx_x, idx_y)
        ranks_x = _ranks(-sims_x[i, union])
        ranks_y = _ranks(-sims_y[i, union])
        if np.std(ranks_x) < 1e-12 or np.std(ranks_y) < 1e-12:
            continue
        correlations.append(float(np.corrcoef(ranks_x, ranks_y)[0, 1]))
    if not correlations:
        return 0.0
    return float(np.mean(correlations))


def self_retrieval_consistency(
    x: np.ndarray, y: np.ndarray, *, k: int = 10
) -> float:
    """How often does the kNN graph of x agree with the kNN graph of y on
    the same point set?

    This is a behavioral cousin of mutual_knn that is exposed as its own name
    because it is what dense-retrieval papers actually report.
    """

    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must share n_samples")
    if not 0 < k < x.shape[0]:
        raise ValueError("k must satisfy 0 < k < n_samples")
    knn_x = _knn_indices(x, k=k)
    knn_y = _knn_indices(y, k=k)
    overlaps = [
        len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(knn_x, knn_y)
    ]
    return float(np.mean(overlaps))


def _topk_indices(queries: np.ndarray, bank: np.ndarray, *, k: int) -> np.ndarray:
    sims = _row_normalize(queries) @ _row_normalize(bank).T
    return np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(values.shape[0], dtype=np.float64)
    return ranks
