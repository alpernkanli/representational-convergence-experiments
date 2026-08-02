"""Representation convergence lab utilities."""

from .alignment import best_layer_alignment
from .behavior import (
    retrieval_rank_agreement,
    self_retrieval_consistency,
    topk_retrieval_overlap,
)
from .calibration import calibrate_metric_suite, calibrate_permutation
from .clusters import best_jaccard_matches, jaccard
from .data import make_clustered_embeddings
from .metrics import (
    distance_correlation,
    linear_cka,
    metric_functions,
    metric_suite,
    mutual_knn,
    pairwise_distance_correlation,
    paired_cosine,
)
from .model_registry import TEXT_MODELS, VISION_MODELS, all_models, resolve_model_id
from .preprocess import normalize_rows, prepare_features, remove_outliers
from .provenance import sha256_file, write_artifact_metadata
from .probes import (
    ProbeResult,
    concept_direction,
    linear_probe_accuracy,
    subspace_principal_angles,
)
from .spectral import (
    covariance_eigenvalue_correlation,
    covariance_eigenvalues,
    graph_laplacian_alignment,
    laplacian_spectrum_correlation,
    spectral_overlap,
)
from .transforms import (
    anisotropic_scaling,
    fourier_basis_change,
    isotropic_scaling,
    local_noise,
    nonlinear_warp,
    orthogonal_rotation,
    scramble_local_keep_global,
    shuffle_global_keep_local,
)

__all__ = [
    "anisotropic_scaling",
    "best_jaccard_matches",
    "best_layer_alignment",
    "calibrate_metric_suite",
    "calibrate_permutation",
    "concept_direction",
    "covariance_eigenvalue_correlation",
    "covariance_eigenvalues",
    "distance_correlation",
    "fourier_basis_change",
    "graph_laplacian_alignment",
    "laplacian_spectrum_correlation",
    "isotropic_scaling",
    "jaccard",
    "linear_cka",
    "linear_probe_accuracy",
    "local_noise",
    "make_clustered_embeddings",
    "metric_functions",
    "metric_suite",
    "mutual_knn",
    "nonlinear_warp",
    "normalize_rows",
    "orthogonal_rotation",
    "paired_cosine",
    "pairwise_distance_correlation",
    "prepare_features",
    "ProbeResult",
    "remove_outliers",
    "resolve_model_id",
    "retrieval_rank_agreement",
    "self_retrieval_consistency",
    "scramble_local_keep_global",
    "shuffle_global_keep_local",
    "spectral_overlap",
    "sha256_file",
    "subspace_principal_angles",
    "TEXT_MODELS",
    "topk_retrieval_overlap",
    "VISION_MODELS",
    "write_artifact_metadata",
    "all_models",
]
