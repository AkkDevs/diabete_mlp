"""Métriques de classification binaire adaptées aux données déséquilibrées."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

type Float32Array = NDArray[np.float32]
type Int64Array = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Ensemble complet et immuable des métriques d'évaluation."""

    threshold: float
    recall: float
    precision: float
    f1: float
    roc_auc: float
    pr_auc: float
    accuracy: float
    tp: int
    fp: int
    fn: int
    tn: int


def logits_to_probs(logits: Float32Array) -> Float32Array:
    """Convertit des logits bruts en probabilités via scipy.special.expit (C natif)."""
    return np.asarray(expit(logits), dtype=np.float32)


def compute_pr_auc(y_true: Int64Array, y_probs: Float32Array) -> float:
    """Calcule uniquement la PR-AUC (utile pour le suivi léger par epoch)."""
    return float(average_precision_score(y_true, y_probs))


def compute_binary_metrics(
    y_true: Int64Array,
    y_probs: Float32Array,
    threshold: float = 0.5,
) -> BinaryMetrics:
    """Calcule les métriques de classification binaire pour un seuil donné."""
    y_pred = (y_probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())

    return BinaryMetrics(
        threshold=float(threshold),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_probs)),
        pr_auc=compute_pr_auc(y_true, y_probs),
        accuracy=float(accuracy_score(y_true, y_pred)),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def find_optimal_threshold(
    y_true: Int64Array,
    y_probs: Float32Array,
    min_recall: float = 0.0,
) -> float:
    """Trouve sur la Validation le seuil maximisant le F1 (sous contrainte de Rappel minimal)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    p = precisions[:-1]
    r = recalls[:-1]

    denom = p + r
    f1_scores = np.where(denom > 0.0, 2.0 * p * r / denom, 0.0)

    valid_mask = r >= min_recall
    if not np.any(valid_mask):
        best_idx = int(np.argmax(f1_scores))
    else:
        masked_f1 = np.where(valid_mask, f1_scores, -1.0)
        best_idx = int(np.argmax(masked_f1))

    return float(thresholds[best_idx])
