"""Embedding loading helpers for real-representation smoke tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def load_embedding_matrix(path: str | Path) -> np.ndarray:
    """Load a 2D embedding matrix from .npy, .npz, or .pt/.pth."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix == ".npz":
        arr = _load_npz(path)
    elif path.suffix in {".pt", ".pth"}:
        arr = _load_torch(path)
    else:
        raise ValueError(f"unsupported embedding file type: {path.suffix}")

    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim not in {2, 3}:
        raise ValueError(
            f"expected a 2D matrix or 3D layer tensor, got shape {arr.shape}"
        )
    return arr


def _load_npz(path: Path) -> Any:
    data = np.load(path)
    if len(data.files) == 1:
        return data[data.files[0]]
    for key in ("embeddings", "features", "feats", "x"):
        if key in data.files:
            return data[key]
    raise ValueError(f"{path} has multiple arrays; expected one or a known key")


def _load_torch(path: Path) -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("loading .pt/.pth files requires installing torch") from exc

    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()
    if isinstance(obj, dict):
        for key in ("embeddings", "features", "feats", "x", "hidden_states"):
            value = obj.get(key)
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().numpy()
            if isinstance(value, list) and all(
                isinstance(item, torch.Tensor) for item in value
            ):
                return torch.stack(value, dim=1).detach().cpu().numpy()
            if value is not None:
                return value
    if isinstance(obj, list) and all(isinstance(item, torch.Tensor) for item in obj):
        return torch.stack(obj, dim=1).detach().cpu().numpy()
    raise ValueError(f"could not find an embedding tensor in {path}")
