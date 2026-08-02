import importlib.util
from pathlib import Path


def _load_experiment():
    path = Path(__file__).resolve().parents[1] / "experiments" / "gallery_size_mirage.py"
    spec = importlib.util.spec_from_file_location("gallery_size_mirage", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_exact_pair_agreement_drops_as_gallery_gets_denser():
    exp = _load_experiment()
    image, text, labels = exp._make_paired_umwelten(
        n_classes=16,
        max_items_per_class=32,
        dim=48,
        class_signal=4.0,
        detail_signal=0.75,
        noise=0.08,
        seed=13,
    )

    small_idx = exp._balanced_prefix_indices(labels, n_classes=16, items_per_class=2)
    large_idx = exp._balanced_prefix_indices(labels, n_classes=16, items_per_class=32)

    small = exp._score_gallery(
        image[small_idx],
        text[small_idx],
        labels[small_idx],
        items_per_class=2,
    )
    large = exp._score_gallery(
        image[large_idx],
        text[large_idx],
        labels[large_idx],
        items_per_class=32,
    )

    assert small["image_to_text_exact_top1"] > large["image_to_text_exact_top1"]
    assert large["image_to_text_same_class_top1"] > 0.75
    assert large["image_within_modality_same_class_top1"] > 0.75
