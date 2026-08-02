"""List curated model choices for the lab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repconvlab.model_registry import all_models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modality", choices=["all", "text", "vision"], default="all")
    parser.add_argument("--track", default=None)
    args = parser.parse_args()

    models = all_models()
    if args.modality != "all":
        models = tuple(model for model in models if model.modality == args.modality)
    if args.track is not None:
        models = tuple(model for model in models if model.track == args.track)

    print("alias | model_id | family | size | track | feasibility | notes")
    print("--- | --- | --- | --- | --- | --- | ---")
    for model in models:
        print(
            " | ".join(
                [
                    model.alias,
                    model.model_id,
                    model.family,
                    model.size,
                    model.track,
                    model.feasibility,
                    model.notes,
                ]
            )
        )


if __name__ == "__main__":
    main()
