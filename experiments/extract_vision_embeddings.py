"""Extract image features from feasible vision models.

The first path is PRH/Cave-lite: DINOv2 small/base over a local image folder.

Examples:
    python3 experiments/extract_vision_embeddings.py \
      --model dinov2-small \
      --images path/to/images \
      --output outputs/embeddings/dinov2_small.npy

    python3 experiments/extract_vision_embeddings.py \
      --model clip-vit-b32 \
      --images path/to/images \
      --output outputs/embeddings/clip_b32.npy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repconvlab.model_registry import resolve_model_id
from repconvlab.provenance import write_artifact_metadata

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model alias, HF id, or timm id")
    parser.add_argument(
        "--revision",
        default=None,
        help="HF commit for transformers backend; timm assets are pinned by package/model id",
    )
    parser.add_argument("--images", required=True, help="image directory or newline-delimited image manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--backend", choices=["auto", "timm", "transformers"], default="auto")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()

    torch, Image = _load_base_deps()
    device = _pick_device(torch, args.device)
    model_id = resolve_model_id(args.model)
    image_paths = _image_paths(args.images)

    if _use_timm(model_id, args.backend):
        if args.revision:
            raise SystemExit("--revision is currently supported only by the transformers vision backend")
        matrix = _extract_timm(torch, Image, model_id, image_paths, args.batch_size, device)
    else:
        matrix = _extract_transformers(
            torch,
            Image,
            model_id,
            image_paths,
            args.batch_size,
            device,
            revision=args.revision,
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, matrix)
    manifest_path = Path(args.images)
    inputs = {"image_manifest": manifest_path} if manifest_path.is_file() else {}
    sidecar = write_artifact_metadata(
        output_path,
        kind="vision_embeddings",
        inputs=inputs,
        parameters={
            "model_alias": args.model,
            "model_id": model_id,
            "requested_revision": args.revision,
            "backend": args.backend,
            "device": device,
            "shape": list(matrix.shape),
            "image_count": len(image_paths),
            "ordered_images": [str(path) for path in image_paths],
        },
    )
    print(f"Model: {model_id}")
    print(f"Images: {len(image_paths)}")
    print(f"Wrote {output_path} with shape {matrix.shape} on device {device}")
    print(f"Wrote provenance {sidecar}")


def _load_base_deps():
    try:
        import torch
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("Install dependencies with: python3 -m pip install -r requirements.txt") from exc
    return torch, Image


def _pick_device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _image_paths(path: str) -> list[Path]:
    root = Path(path)
    if root.is_dir():
        paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    else:
        paths = [
            Path(line.strip())
            for line in root.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
    if not paths:
        raise ValueError(f"no images found at {path}")
    return paths


def _use_timm(model_id: str, backend: str) -> bool:
    if backend == "timm":
        return True
    if backend == "transformers":
        return False
    return model_id.startswith("timm/")


def _extract_timm(torch, Image, model_id: str, image_paths: list[Path], batch_size: int, device: str):
    try:
        import timm
        from timm.data import create_transform, resolve_model_data_config
    except ImportError as exc:
        raise SystemExit("timm is required for timm vision models") from exc

    timm_id = f"hf_hub:{model_id}" if model_id.startswith("timm/") else model_id
    model = timm.create_model(timm_id, pretrained=True, num_classes=0).to(device).eval()
    transform = create_transform(
        **resolve_model_data_config(model),
        is_training=False,
    )

    outputs = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            images = [_open_image(Image, path) for path in batch_paths]
            pixels = torch.stack([transform(image) for image in images]).to(device)
            feats = model(pixels)
            feats = torch.nn.functional.normalize(feats, dim=-1)
            outputs.append(feats.cpu().float().numpy())
    return np.vstack(outputs)


def _extract_transformers(
    torch,
    Image,
    model_id: str,
    image_paths: list[Path],
    batch_size: int,
    device: str,
    *,
    revision: str | None,
):
    try:
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:
        raise SystemExit("transformers is required for this vision backend") from exc

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision).to(device).eval()

    outputs = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            images = [_open_image(Image, path) for path in image_paths[start : start + batch_size]]
            inputs = processor(images=images, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            if hasattr(model, "get_image_features"):
                feats = model.get_image_features(**inputs)
            else:
                out = model(**inputs)
                feats = getattr(out, "pooler_output", None)
                if feats is None:
                    hidden = getattr(out, "last_hidden_state")
                    feats = hidden[:, 0, :]
            feats = torch.nn.functional.normalize(feats, dim=-1)
            outputs.append(feats.cpu().float().numpy())
    return np.vstack(outputs)


def _open_image(Image, path: Path):
    image = Image.open(path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


if __name__ == "__main__":
    main()
