import numpy as np

from repconvlab.behavior import (
    retrieval_rank_agreement,
    self_retrieval_consistency,
    topk_retrieval_overlap,
)
from repconvlab.data import make_clustered_embeddings
from repconvlab.transforms import local_noise, orthogonal_rotation


def test_topk_retrieval_overlap_high_under_rotation():
    x = make_clustered_embeddings(seed=7).embeddings
    y = orthogonal_rotation(x, seed=7)
    score = topk_retrieval_overlap(x, x, y, y, k=10)
    assert score > 0.95


def test_self_retrieval_consistency_drops_under_strong_noise():
    x = make_clustered_embeddings(seed=8).embeddings
    quiet = local_noise(x, noise_scale=0.05, seed=8)
    loud = local_noise(x, noise_scale=2.0, seed=8)
    assert self_retrieval_consistency(x, quiet, k=10) > self_retrieval_consistency(
        x, loud, k=10
    )


def test_rank_agreement_high_for_identity():
    x = make_clustered_embeddings(seed=9).embeddings
    score = retrieval_rank_agreement(x, x, x, x, k=30)
    assert score > 0.99
