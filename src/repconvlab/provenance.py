"""Small provenance sidecars for machine-local embeddings and public results."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact_metadata(
    artifact: str | Path,
    *,
    kind: str,
    parameters: dict[str, Any],
    inputs: dict[str, str | Path] | None = None,
) -> Path:
    """Write ``<artifact>.meta.json`` with hashes, parameters, and versions."""

    artifact_path = Path(artifact)
    input_rows = {}
    for name, raw_path in (inputs or {}).items():
        path = Path(raw_path)
        input_rows[name] = {
            "path": str(path),
            "sha256": sha256_file(path),
        }
    metadata = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "kind": kind,
        "artifact": {
            "path": str(artifact_path),
            "sha256": sha256_file(artifact_path),
        },
        "inputs": input_rows,
        "parameters": parameters,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {
                name: _package_version(name)
                for name in ("numpy", "torch", "transformers", "timm", "nltk")
            },
        },
    }
    sidecar = artifact_path.with_suffix(artifact_path.suffix + ".meta.json")
    sidecar.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return sidecar


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
