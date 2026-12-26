"""Tests du MLP PyTorch, de sa sérialisation sûre et des métriques."""

from pathlib import Path

import numpy as np
import pytest

from diabete_mlp.metrics import compute_binary_metrics, find_optimal_threshold
from diabete_mlp.model import (
    DiabetesMLP,
    MLPConfig,
    count_parameters,
    load_model_artifacts,
    predict_probabilities,
    save_model_artifacts,
)


def test_mlp_config_validation() -> None:
    with pytest.raises(ValueError):
        MLPConfig(hidden_dims=(), activation="relu", dropout=0.1)
    with pytest.raises(ValueError):
        MLPConfig(hidden_dims=(16,), activation="relu", dropout=1.0)


def test_model_save_load_preserves_predictions(tmp_path: Path) -> None:
    cfg = MLPConfig(hidden_dims=(32, 16), activation="leaky_relu", dropout=0.05)
    model = DiabetesMLP(cfg)
    assert count_parameters(model) == 1057

    x = np.linspace(-1.0, 1.0, 30, dtype=np.float32).reshape(2, 15)
    probs_before = predict_probabilities(model, x)

    weights_path = tmp_path / "w.pt"
    meta_path = tmp_path / "meta.json"
    save_model_artifacts(model, weights_path, meta_path, threshold=0.35)
    reloaded, thr = load_model_artifacts(weights_path, meta_path)

    assert thr == pytest.approx(0.35)
    assert np.allclose(predict_probabilities(reloaded, x), probs_before, atol=1e-7)


def test_metrics_and_threshold_validation() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    probs = np.array([0.1, 0.2, 0.7, 0.9], dtype=np.float32)

    m = compute_binary_metrics(y, probs, threshold=0.5)
    assert m.tp == 2 and m.tn == 2 and m.fp == 0 and m.fn == 0
    assert m.f1 == pytest.approx(1.0)
    assert find_optimal_threshold(y, probs, min_recall=0.5) == pytest.approx(0.7, abs=1e-5)

    with pytest.raises(ValueError):
        find_optimal_threshold(y, probs, min_recall=1.2)
