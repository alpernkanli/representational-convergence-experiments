"""Extract text features from an open Hugging Face model.

This is intentionally small and practical for a MacBook-class machine. It can
run on MPS when available, falls back to CPU, and writes either a plain
`[samples, dim]` matrix or a PRH-style `[samples, layers, dim]` tensor.

Example:
    python3 experiments/extract_open_model_embeddings.py \
      --model qwen35-4b \
      --prompts data/prompts/semantic_invariants.txt \
      --output outputs/embeddings/qwen35_4b_layers.npy \
      --save-layers --dtype auto

Memory note: `--dtype auto` picks fp16 on MPS/CUDA and fp32 on CPU. Override
with `--dtype fp32|fp16|bf16` if needed. fp16 roughly halves the loaded model
size relative to fp32 (e.g. Qwen3.5-9B ~18GB instead of ~36GB).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repconvlab.model_registry import resolve_model_id
from repconvlab.provenance import write_artifact_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model alias, Hugging Face id, or path")
    parser.add_argument(
        "--revision",
        default=None,
        help="Hugging Face branch/tag/commit; use a commit hash for release evidence",
    )
    parser.add_argument("--prompts", required=True, help="newline-delimited text file")
    parser.add_argument("--output", required=True, help="output .npy path")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--model-type", choices=["auto", "causal", "encoder"], default="auto")
    parser.add_argument("--pool", choices=["avg", "last"], default="avg")
    parser.add_argument("--save-layers", action="store_true")
    parser.add_argument("--layers", nargs="*", type=int, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="auto prefers MPS, then CUDA, then CPU",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "fp32", "fp16", "bf16"],
        help="auto = fp16 on mps/cuda, fp32 on cpu",
    )
    args = parser.parse_args()

    torch, AutoModel, AutoModelForCausalLM, AutoTokenizer = _load_hf()
    device = _pick_device(torch, args.device)
    dtype = _pick_dtype(torch, args.dtype, device)
    prompts = _read_prompts(args.prompts)
    model_id = resolve_model_id(args.model)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code or args.model_type == "causal",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs = {
        "trust_remote_code": args.trust_remote_code,
        "output_hidden_states": True,
        "revision": args.revision,
    }
    if dtype is not None:
        model_kwargs["dtype"] = dtype
    if args.model_type == "causal":
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    elif args.model_type == "encoder":
        model = AutoModel.from_pretrained(model_id, **model_kwargs)
        model = _encoder_only_if_seq2seq(model)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        except (ValueError, OSError):
            model = AutoModel.from_pretrained(model_id, **model_kwargs)
            model = _encoder_only_if_seq2seq(model)

    model.to(device)
    model.eval()

    features = []
    with torch.no_grad():
        for start in range(0, len(prompts), args.batch_size):
            batch = prompts[start : start + args.batch_size]
            tokens = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            # Explicit kwarg at forward time — transformers 5.x no longer
            # honors the config-level output_hidden_states for some causal LMs.
            output = model(**tokens, output_hidden_states=True)
            hidden_states = getattr(output, "hidden_states", None)
            if args.save_layers:
                if hidden_states is None:
                    raise RuntimeError("model did not return hidden_states")
                selected = list(hidden_states)
                if args.layers is not None:
                    selected = [selected[index] for index in args.layers]
                pooled_layers = [
                    _pool_hidden_state(torch, hidden, tokens["attention_mask"], args.pool)
                    for hidden in selected
                ]
                batch_features = torch.stack(pooled_layers, dim=1)
            else:
                hidden = getattr(output, "last_hidden_state", None)
                if hidden is None:
                    if hidden_states is None:
                        raise RuntimeError("model returned neither last_hidden_state nor hidden_states")
                    hidden = hidden_states[-1]
                batch_features = _pool_hidden_state(
                    torch, hidden, tokens["attention_mask"], args.pool
                )
            batch_features = torch.nn.functional.normalize(batch_features, dim=-1)
            features.append(batch_features.cpu().float().numpy())

    matrix = np.concatenate(features, axis=0)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, matrix)
    dtype_label = str(dtype).replace("torch.", "") if dtype is not None else "default"
    revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    sidecar = write_artifact_metadata(
        output_path,
        kind="text_embeddings",
        inputs={"prompts": args.prompts},
        parameters={
            "model_alias": args.model,
            "model_id": model_id,
            "model_revision": revision,
            "requested_revision": args.revision,
            "model_type": args.model_type,
            "pool": args.pool,
            "save_layers": args.save_layers,
            "layers": args.layers,
            "max_length": args.max_length,
            "dtype": dtype_label,
            "device": device,
            "shape": list(matrix.shape),
        },
    )
    print(f"Model: {model_id}")
    print(f"Wrote {output_path} with shape {matrix.shape} on device {device} (dtype {dtype_label})")
    print(f"Wrote provenance {sidecar}")


def _load_hf():
    try:
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "This script requires the optional open-model dependencies.\n"
            "Install them with: python3 -m pip install -r requirements.txt"
        ) from exc
    return torch, AutoModel, AutoModelForCausalLM, AutoTokenizer


def _pick_device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _encoder_only_if_seq2seq(model):
    """Replace an encoder-decoder model with just its encoder for representation extraction.

    Many encoder-decoder models (T5, BART, Pegasus) fail a plain forward pass
    without decoder inputs. For our purposes we only want encoder hidden states.
    Pulling out .encoder gives us a callable that runs cleanly on (input_ids,
    attention_mask) and returns BaseModelOutput with hidden_states intact.
    """
    if getattr(model.config, "is_encoder_decoder", False) and hasattr(model, "encoder"):
        return model.encoder
    return model


def _pick_dtype(torch, requested: str, device: str):
    """Resolve --dtype to a torch dtype or None (leave to from_pretrained default).

    auto: fp16 on accelerator devices, fp32 on CPU. fp16 halves model memory
    relative to fp32 with no impact on hidden-state semantics for inference.
    """
    if requested == "fp32":
        return torch.float32
    if requested == "fp16":
        return torch.float16
    if requested == "bf16":
        return torch.bfloat16
    # auto
    if device in ("mps", "cuda"):
        return torch.float16
    return torch.float32


def _read_prompts(path: str) -> list[str]:
    prompts = [
        line.strip()
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not prompts:
        raise ValueError(f"no prompts found in {path}")
    return prompts


def _pool_hidden_state(torch, hidden, attention_mask, pool: str):
    if pool == "last":
        # Tokenizer uses left-padding, so the final position is the last
        # non-padding token for causal models.
        return hidden[:, -1, :]
    mask = attention_mask.unsqueeze(-1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


if __name__ == "__main__":
    main()
