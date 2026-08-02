"""Fetch local reading copies of the canon, and the source trees this lab reads.

This repository hosts no upstream material at all.  Three of the five source
trees publish no licence, so no redistribution right is granted; the other two
and the PDFs are simply not ours to mirror when a pinned archive and a recorded
checksum do the same job.  What is committed is this fetcher and the checksums.

    python3 scripts/fetch_papers.py all        # the ten PDFs
    python3 scripts/fetch_papers.py --source   # the source trees experiments read

Existing directories are left alone, so re-running is safe.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import ssl
import tarfile
import urllib.request
from pathlib import Path


def _ssl_context() -> ssl.SSLContext:
    """Trust store that works on python.org macOS builds.

    Those ship without the system roots wired into OpenSSL, so a plain urlopen
    fails with CERTIFICATE_VERIFY_FAILED. certifi is already an indirect
    dependency via requests; fall back to the default context without it.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


# Every upstream tree the experiments read. None of them ship with this
# repository: three publish no LICENSE at all, and the other two are simply not
# ours to mirror when a pinned archive and a recorded checksum do the same job.
SOURCES = {
    "aristotelian": (
        "https://github.com/mlbio-epfl/Aristotelian/archive/refs/heads/main.tar.gz",
        "Aristotelian-main",
        "M3 permutation-null calibration, and half of M1's capability corpus",
    ),
    "multidimensional_features": (
        "https://github.com/JoshEngels/MultiDimensionalFeatures/archive/refs/heads/main.tar.gz",
        "MultiDimensionalFeatures-main",
        "µ3 released SAE clusters, and half of M1's capability corpus",
    ),
    "linear_rep_geometry": (
        "https://github.com/KihoPark/linear_rep_geometry/archive/refs/heads/main.tar.gz",
        "linear_rep_geometry-main",
        "µ1 word pairs and paired multilingual contexts",
    ),
    "cave_umwelten": (
        "https://github.com/akoepke/cave_umwelten/archive/refs/heads/main.tar.gz",
        "cave_umwelten-main",
        "M2 reference implementation",
    ),
    # setup.py carries an MIT classifier but the repository ships no LICENSE
    # and therefore no copyright notice, so MIT's own condition that the
    # notice travel with every copy cannot be met. Treated as unlicensed.
    "platonic_rep": (
        "https://github.com/minyoungg/platonic-rep/archive/refs/heads/main.tar.gz",
        "platonic-rep-main",
        "M1 layer-pair alignment search reference",
    ),
}


PAPERS = {
    "m1": ("2405.07987", "platonic-representation-hypothesis.pdf"),
    "m2": ("2604.18572", "back-into-platos-cave.pdf"),
    "m3": ("2602.14486", "aristotelian-view.pdf"),
    "mu1": ("2311.03658", "linear-representation-hypothesis.pdf"),
    "mu2": ("2406.01506", "categorical-hierarchical-concepts.pdf"),
    "mu3": ("2405.14860", "not-all-features-linear.pdf"),
    "mu4": ("2502.00873", "trigonometry-addition.pdf"),
    "mu5": ("2605.01148", "arithmetic-in-the-wild.pdf"),
    "mu6": ("2210.13382", "emergent-world-representations.pdf"),
    "mu7": ("2604.20817", "convergent-evolution.pdf"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paper", choices=["all", *PAPERS], default="all", nargs="?")
    parser.add_argument("--output-dir", default="papers")
    parser.add_argument(
        "--source",
        action="store_true",
        help="fetch the five upstream source trees instead of the PDFs",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.source:
        _fetch_sources(output_dir)
        return
    selected = PAPERS.items() if args.paper == "all" else [(args.paper, PAPERS[args.paper])]
    for key, (arxiv_id, filename) in selected:
        path = output_dir / filename
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        print(f"{key}: {url} -> {path}")
        request = urllib.request.Request(url, headers={"User-Agent": "representation-convergence-experiments/0.1"})
        with urllib.request.urlopen(request, context=_ssl_context()) as response:
            payload = response.read()
        if not payload.startswith(b"%PDF"):
            raise SystemExit(f"{url} did not return a PDF")
        path.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {filename}\n")
        print(f"  sha256 {digest}")


def _fetch_sources(output_dir: Path) -> None:
    for key, (url, directory, purpose) in SOURCES.items():
        target = output_dir / directory
        if target.exists():
            print(f"{key}: already present at {target}")
            continue
        print(f"{key}: {url} -> {target}  ({purpose})")
        request = urllib.request.Request(url, headers={"User-Agent": "representation-convergence-experiments/0.1"})
        with urllib.request.urlopen(request, context=_ssl_context()) as response:
            payload = response.read()
        digest = hashlib.sha256(payload).hexdigest()
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            archive.extractall(output_dir, filter="data")
        if not target.exists():
            raise SystemExit(f"{url} did not extract to {directory}")
        (output_dir / f"{directory}.sha256").write_text(f"{digest}  {directory}.tar.gz\n")
        print(f"  sha256 {digest} (archive)")
    print(
        "\nThese trees are not redistributed by this repository and carry no upstream\n"
        "licence or are simply not ours to mirror. They stay machine-local."
    )


if __name__ == "__main__":
    main()
