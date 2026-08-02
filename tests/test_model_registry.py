from repconvlab.model_registry import models_by_track, resolve_model_id


def test_resolve_model_alias():
    assert resolve_model_id("qwen35-4b") == "Qwen/Qwen3.5-4B"


def test_unknown_model_passes_through_as_hf_id():
    assert resolve_model_id("org/custom-model") == "org/custom-model"


def test_prh_lite_has_vision_models():
    models = models_by_track("prh-lite")

    assert {model.alias for model in models} >= {"dinov2-small", "dinov2-base"}
