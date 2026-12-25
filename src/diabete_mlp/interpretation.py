"""Métadonnées d'interprétation globale (permutation groupée) et locale (écarts Z-score)."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
import json
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.typing import NDArray

from diabete_mlp.model import DiabetesMLP, predict_probabilities
from diabete_mlp.preprocessing import PreprocessorState
from diabete_mlp.schema import NUMERIC_FEATURES, PatientInput

if TYPE_CHECKING:
    from diabete_mlp.metrics import BinaryMetrics


class InterpretationDict(TypedDict):
    """Schéma JSON typé des métadonnées d'interprétation."""

    target_labels: dict[str, str]
    decision_threshold: float
    test_metrics: dict[str, float]
    permutation_importances: list[tuple[str, float]]


@dataclass(frozen=True, slots=True)
class InterpretationMetadata:
    """Informations immuables sauvegardées pour interpréter les prédictions en production."""

    target_labels: Mapping[str, str]
    decision_threshold: float
    test_metrics: Mapping[str, float]
    permutation_importances: tuple[tuple[str, float], ...]

    def to_json(self, path: Path) -> None:
        """Sauvegarde les métadonnées d'interprétation en JSON."""
        payload: InterpretationDict = {
            "target_labels": dict(self.target_labels),
            "decision_threshold": float(self.decision_threshold),
            "test_metrics": {k: float(v) for k, v in self.test_metrics.items()},
            "permutation_importances": [
                (name, float(score)) for name, score in self.permutation_importances
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "InterpretationMetadata":
        """Recharge les métadonnées d'interprétation depuis JSON."""
        raw: InterpretationDict = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            target_labels=MappingProxyType({str(k): str(v) for k, v in raw["target_labels"].items()}),
            decision_threshold=float(raw["decision_threshold"]),
            test_metrics=MappingProxyType({str(k): float(v) for k, v in raw["test_metrics"].items()}),
            permutation_importances=tuple(
                (str(item[0]), float(item[1])) for item in raw["permutation_importances"]
            ),
        )


def _compute_group_importances(
    model: DiabetesMLP,
    x_val: NDArray[np.float32],
    y_val: NDArray[np.int64],
    groups: tuple[tuple[str, tuple[int, ...]], ...],
    random_state: int,
    n_repeats: int,
) -> tuple[tuple[str, float], ...]:
    """Mesure la baisse moyenne de PR-AUC en permutant chaque groupe de colonnes d'un bloc."""
    from diabete_mlp.metrics import compute_pr_auc

    rng = np.random.default_rng(random_state)
    baseline_pr_auc = compute_pr_auc(y_val, predict_probabilities(model, x_val))
    work = np.array(x_val, dtype=np.float32, copy=True)
    n_rows = int(work.shape[0])

    importances: list[tuple[str, float]] = []
    for group_name, col_indices in groups:
        original_block = work[:, col_indices].copy()
        drops = [
            baseline_pr_auc
            - compute_pr_auc(
                y_val,
                predict_probabilities(
                    model,
                    _with_permuted_block(work, col_indices, original_block, rng.permutation(n_rows)),
                ),
            )
            for _ in range(n_repeats)
        ]
        work[:, col_indices] = original_block
        importances.append((group_name, float(np.mean(drops))))

    return tuple(sorted(importances, key=lambda item: item[1], reverse=True))


def _with_permuted_block(
    work: NDArray[np.float32],
    col_indices: tuple[int, ...],
    original_block: NDArray[np.float32],
    perm: NDArray[np.intp],
) -> NDArray[np.float32]:
    work[:, col_indices] = original_block[perm]
    return work


def compute_grouped_permutation_importance(
    model: DiabetesMLP,
    x_val: NDArray[np.float32],
    y_val: NDArray[np.int64],
    feature_names: tuple[str, ...],
    random_state: int,
    n_repeats: int = 3,
) -> tuple[tuple[str, float], ...]:
    """Permutation groupée par variable métier (préserve la cohérence One-Hot)."""
    grouped: dict[str, list[int]] = {}
    for idx, name in enumerate(feature_names):
        logical_name = (
            "gender"
            if name.startswith("gender_")
            else "smoking_history"
            if name.startswith("smoking_")
            else name
        )
        grouped.setdefault(logical_name, []).append(idx)

    groups = tuple((name, tuple(indices)) for name, indices in grouped.items())
    return _compute_group_importances(model, x_val, y_val, groups, random_state, n_repeats)


def build_interpretation_metadata(
    decision_threshold: float,
    test_metrics: "BinaryMetrics",
    permutation_importances: tuple[tuple[str, float], ...],
) -> InterpretationMetadata:
    """Construit l'objet immuable prêt à être sérialisé dans models/."""
    metrics_dict = MappingProxyType(
        {f.name: float(getattr(test_metrics, f.name)) for f in fields(test_metrics)}
    )
    return InterpretationMetadata(
        target_labels=MappingProxyType({"0": "Non diabétique", "1": "Diabétique"}),
        decision_threshold=float(decision_threshold),
        test_metrics=metrics_dict,
        permutation_importances=permutation_importances,
    )


def compute_numeric_zscores(
    patient: PatientInput,
    state: PreprocessorState,
) -> tuple[tuple[str, float, float], ...]:
    """Retourne (nom, valeur_brute, ecart_z) pour expliquer un patient face au Train."""
    raw_values = (
        patient.age,
        patient.bmi,
        patient.HbA1c_level,
        patient.blood_glucose_level,
    )
    return tuple(
        (name, float(val), float((val - mean) / std))
        for name, val, mean, std in zip(
            NUMERIC_FEATURES,
            raw_values,
            state.numeric_means,
            state.numeric_stds,
            strict=True,
        )
    )
