"""Curated model choices for this lab."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    model_id: str
    modality: str
    family: str
    size: str
    track: str
    feasibility: str
    notes: str


TEXT_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("qwen25-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "text", "Qwen2.5", "1.5B", "open-dense", "easy", "Small cached dense causal model used for depth controls and intervention smoke tests."),
    ModelSpec("pythia-410m", "EleutherAI/pythia-410m", "text", "Pythia", "410M", "open-dense", "easy", "Independent GPT-NeoX-family checkpoint for architecture breadth."),
    ModelSpec("smollm2-360m", "HuggingFaceTB/SmolLM2-360M-Instruct", "text", "SmolLM2", "360M", "open-dense", "easy", "Compact Llama-style dense checkpoint for a third public architecture family."),
    ModelSpec("qwen35-4b", "Qwen/Qwen3.5-4B", "text", "Qwen3.5", "4B", "qwen35-scaling", "good", "Good same-family pair with qwen35-9b; multimodal model, use text path for text-only features."),
    ModelSpec("qwen35-9b", "Qwen/Qwen3.5-9B", "text", "Qwen3.5", "9B", "qwen35-scaling", "good", "Strong main scaling endpoint. ~18GB fp16 / ~36GB fp32 from HF (any local Ollama copy is GGUF and not readable by this HF-transformers extractor)."),
    ModelSpec("qwen3-4b", "Qwen/Qwen3-4B", "text", "Qwen3", "4B", "qwen3-scaling", "good", "Clean text-model scaling candidate."),
    ModelSpec("qwen3-8b", "Qwen/Qwen3-8B", "text", "Qwen3", "8B", "qwen3-scaling", "good", "Comparable size to Llama 3.1 8B / Ministral 8B."),
    ModelSpec("llama32-1b", "meta-llama/Llama-3.2-1B", "text", "Llama 3.2", "1B", "llama32-scaling", "easy", "Strict Llama 3.2 scaling track."),
    ModelSpec("llama32-3b", "meta-llama/Llama-3.2-3B", "text", "Llama 3.2", "3B", "llama32-scaling", "easy", "Strict Llama 3.2 scaling track."),
    ModelSpec("llama31-8b", "meta-llama/Llama-3.1-8B", "text", "Llama 3.1", "8B", "llama-reference", "good", "Use as nearby larger Llama reference, not same-version scaling."),
    ModelSpec("gemma3-4b-it", "google/gemma-3-4b-it", "text", "Gemma 3", "4B", "modern-small", "good", "Useful alternative family; instruction tuned."),
    ModelSpec("phi4-mini", "microsoft/Phi-4-mini-instruct", "text", "Phi-4", "3.8B", "modern-small", "good", "Compact non-scaling comparison point; requires trust_remote_code in Transformers."),
    ModelSpec("ministral-8b", "mistralai/Ministral-8B-Instruct-2410", "text", "Ministral", "8B", "modern-8b", "good", "Mistral-family 8B comparison point; license differs from Apache/MIT families."),
    ModelSpec("gpt2", "openai-community/gpt2", "text", "GPT-2", "124M", "open-dense", "easy", "Oldest architecture family in the lab; the µ3 SAE is trained on its layer 7, so µ2 and µ3 both pin to it."),
    ModelSpec("contra-t5-small", "thesephist/contra-bottleneck-t5-small-wikipedia", "text", "Contra T5", "small", "caption-encoder", "easy", "Caption encoder for M2/M3. Deliberately not CLIP, whose contrastive training would presuppose the cross-modal alignment being measured."),
    ModelSpec("contra-t5-base", "thesephist/contra-bottleneck-t5-base-wikipedia", "text", "Contra T5", "base", "caption-encoder", "good", "Larger half of the independent within-modality text pair in the M2 depth controls."),
)


VISION_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("dinov2-small", "timm/vit_small_patch14_dinov2.lvd142m", "vision", "DINOv2", "22M", "prh-lite", "easy", "Best first vision backbone for laptop PRH-lite."),
    ModelSpec("dinov2-base", "timm/vit_base_patch14_dinov2.lvd142m", "vision", "DINOv2", "87M", "prh-lite", "good", "Back into Plato's Cave default vision model."),
    ModelSpec("dinov2-reg-base", "timm/vit_base_patch14_reg4_dinov2.lvd142m", "vision", "DINOv2-registers", "87M", "modern-vision", "good", "Modern DINOv2 variant with registers."),
    ModelSpec("clip-vit-b32", "openai/clip-vit-base-patch32", "vision", "CLIP", "base", "contrastive-baseline", "easy", "Classic contrastive image-text baseline."),
    ModelSpec("siglip2-so400m", "timm/ViT-SO400M-14-SigLIP2", "vision", "SigLIP2", "400M", "modern-vision", "ambitious", "Newer multilingual vision-language encoder; heavier than DINOv2 base."),
)


def all_models() -> tuple[ModelSpec, ...]:
    return TEXT_MODELS + VISION_MODELS


def require_cached(alias_or_id: str) -> str:
    """Resolve a model id, failing with the command that fetches it.

    Experiments load with ``local_files_only=True`` so they fail fast instead of
    pulling gigabytes mid-run, which means running one never populates the
    cache.  This lab hosts no weights, so the least it can do is name the
    command that gets them.
    """
    model_id = resolve_model_id(alias_or_id)
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(model_id, local_files_only=True)
    except ImportError:
        return model_id
    except Exception:
        raise SystemExit(
            f"{model_id} is not in the local Hugging Face cache.\n"
            f"This lab hosts no weights. Fetch it with:\n\n"
            f"    hf download {model_id}\n\n"
            f"See docs/runbook.md, 'Obtaining the weights', for the full list."
        ) from None
    return model_id


def get_model(alias_or_id: str) -> ModelSpec:
    for model in all_models():
        if alias_or_id in {model.alias, model.model_id}:
            return model
    raise KeyError(f"unknown model alias/id: {alias_or_id}")


def resolve_model_id(alias_or_id: str) -> str:
    try:
        return get_model(alias_or_id).model_id
    except KeyError:
        return alias_or_id


def models_by_track(track: str) -> tuple[ModelSpec, ...]:
    return tuple(model for model in all_models() if model.track == track)
