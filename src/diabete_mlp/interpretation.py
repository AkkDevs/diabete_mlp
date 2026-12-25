"""Métadonnées d'interprétation globale (permutation groupée) et locale (écarts Z-score)."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from itertools import groupby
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


def _with_permuted_columns(
    x_val: NDArray[np.float32],
    col_indices: tuple[int, ...],
    perm: NDArray[np.intp],
) -> NDArray[np.float32]:
    """Retourne une nouvelle copie de x_val avec uniquement les colonnes du groupe permutées."""
    permuted = np.array(x_val, dtype=np.float32, copy=True)
    permuted[:, col_indices] = x_val[perm][:, col_indices]
    return permuted


def _logical_feature_name(col_name: str) -> str:
    if col_name.startswith("gender_"):
        return "gender"
    if col_name.startswith("smoking_"):
        return "smoking_history"
    return col_name


def _compute_group_importances(
    model: DiabetesMLP,
    x_val: NDArray[np.float32],
    y_val: NDArray[np.int64],
    groups: tuple[tuple[str, tuple[int, ...]], ...],
    random_state: int,
    n_repeats: int,
) -> tuple[tuple[str, float], ...]:
    """Mesure la baisse moyenne de PR-AUC en permutant chaque groupe de colonnes."""
    from diabete_mlp.metrics import compute_pr_auc

    rng = np.random.default_rng(random_state)
    baseline_pr_auc = compute_pr_auc(y_val, predict_probabilities(model, x_val))
    n_rows = int(x_val.shape[0])

    scored = tuple(
        (
            group_name,
            float(
                np.mean(
                    [
                        baseline_pr_auc
                        - compute_pr_auc(
                            y_val,
                            predict_probabilities(
                                model,
                                _with_permuted_columns(x_val, col_indices, rng.permutation(n_rows)),
                            ),
                        )
                        for _ in range(n_repeats)
                    ]
                )
            ),
        )
        for group_name, col_indices in groups
    )
    return tuple(sorted(scored, key=lambda item: item[1], reverse=True))


def compute_grouped_permutation_importance(
    model: DiabetesMLP,
    x_val: NDArray[np.float32],
    y_val: NDArray[np.int64],
    feature_names: tuple[str, ...],
    random_state: int,
    n_repeats: int = 3,
) -> tuple[tuple[str, float], ...]:
    """Permutation groupée par variable métier (préserve la cohérence One-Hot)."""
    sorted_cols = sorted(
        ((idx, _logical_feature_name(name)) for idx, name in enumerate(feature_names)),
        key=lambda pair: pair[1],
    )
    groups = tuple(
        (logical_name, tuple(idx for idx, _ in group))
        for logical_name, group in groupby(sorted_cols, key=lambda pair: pair[1])
    )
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
