"""Entraînement vectorisé du MLP PyTorch (Early Stopping, courbes) et baseline linéaire."""

import copy
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
import torch
from torch import Tensor, nn

from diabete_mlp.config import ProjectConfig
from diabete_mlp.metrics import (
    BinaryMetrics,
    compute_binary_metrics,
    compute_pr_auc,
    find_optimal_threshold,
)
from diabete_mlp.model import DiabetesMLP, MLPConfig, predict_probabilities
from diabete_mlp.preprocessing import DatasetSplits


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Hyperparamètres immuables d'entraînement (construits depuis ProjectConfig)."""

    batch_size: int
    max_epochs: int
    learning_rate: float
    weight_decay: float
    patience: int
    min_recall_for_threshold: float
    pos_weight: float | None = None

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.max_epochs <= 0 or self.patience <= 0:
            raise ValueError("batch_size, max_epochs et patience doivent être > 0.")
        if not 0.0 <= self.min_recall_for_threshold <= 1.0:
            raise ValueError("min_recall_for_threshold doit être dans [0.0, 1.0].")

    @classmethod
    def from_project_config(
        cls,
        config: ProjectConfig,
        *,
        pos_weight: float | None = None,
        max_epochs: int | None = None,
        patience: int | None = None,
    ) -> "TrainingConfig":
        """Construit la configuration d'entraînement à partir des variables `.env`."""
        return cls(
            batch_size=config.batch_size,
            max_epochs=config.max_epochs if max_epochs is None else max_epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            patience=config.patience if patience is None else patience,
            min_recall_for_threshold=config.min_recall,
            pos_weight=pos_weight,
        )


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Résultat complet et immuable d'un entraînement MLP."""

    model: DiabetesMLP
    best_epoch: int
    optimal_threshold: float
    train_losses: tuple[float, ...]
    val_losses: tuple[float, ...]
    val_pr_aucs: tuple[float, ...]
    val_metrics: BinaryMetrics
    test_metrics: BinaryMetrics


@dataclass(frozen=True, slots=True)
class BaselineResult:
    """Résultat immuable de la baseline linéaire (Régression Logistique)."""

    optimal_threshold: float
    val_metrics: BinaryMetrics
    test_metrics: BinaryMetrics


def _to_writable_float_tensor(array: NDArray[np.float32] | NDArray[np.int64]) -> Tensor:
    """Crée un tenseur float32 contigu sans muter le tableau source en lecture seule."""
    return torch.from_numpy(np.array(array, dtype=np.float32, copy=True))


def _evaluate_val_and_test(
    splits: DatasetSplits,
    val_probs: NDArray[np.float32],
    test_probs: NDArray[np.float32],
    min_recall: float,
) -> tuple[float, BinaryMetrics, BinaryMetrics]:
    """Calibre le seuil sur la Validation puis évalue Validation et Test."""
    optimal_threshold = find_optimal_threshold(
        splits.y_val,
        val_probs,
        min_recall=min_recall,
    )
    val_metrics = compute_binary_metrics(splits.y_val, val_probs, threshold=optimal_threshold)
    test_metrics = compute_binary_metrics(splits.y_test, test_probs, threshold=optimal_threshold)
    return optimal_threshold, val_metrics, test_metrics


def _evaluate_epoch_val(
    model: DiabetesMLP,
    x_val_t: Tensor,
    y_val_t: Tensor,
    y_val_np: NDArray[np.int64],
    criterion: nn.Module,
) -> tuple[float, float]:
    """Calcule val_loss et val_pr_auc en une seule passe avant sans gradient."""
    model.eval()
    with torch.inference_mode():
        val_logits = model(x_val_t)
        val_loss = float(criterion(val_logits, y_val_t).item())
        val_probs = torch.sigmoid(val_logits).cpu().numpy().astype(np.float32, copy=False)
    return val_loss, compute_pr_auc(y_val_np, val_probs)


def train_mlp(
    splits: DatasetSplits,
    mlp_config: MLPConfig,
    train_config: TrainingConfig,
    random_state: int,
) -> TrainingResult:
    """Entraîne un DiabetesMLP sur CPU par batching vectorisé et Early Stopping."""
    torch.manual_seed(random_state)

    x_train_t = _to_writable_float_tensor(splits.x_train)
    y_train_t = _to_writable_float_tensor(splits.y_train)
    x_val_t = _to_writable_float_tensor(splits.x_val)
    y_val_t = _to_writable_float_tensor(splits.y_val)

    n_samples = int(x_train_t.size(0))
    batch_size = train_config.batch_size
    generator = torch.Generator().manual_seed(random_state)

    model = DiabetesMLP(mlp_config)
    pos_weight_tensor = (
        torch.tensor([train_config.pos_weight], dtype=torch.float32)
        if train_config.pos_weight is not None
        else None
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_pr_aucs: list[float] = []

    for epoch in range(1, train_config.max_epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, generator=generator)
        batch_loss_sum = 0.0

        for start in range(0, n_samples, batch_size):
            indices = perm[start : start + batch_size]
            x_batch = x_train_t[indices]
            y_batch = y_train_t[indices]

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            batch_loss_sum += float(loss.item()) * int(indices.size(0))

        epoch_train_loss = batch_loss_sum / n_samples
        epoch_val_loss, epoch_val_pr_auc = _evaluate_epoch_val(
            model, x_val_t, y_val_t, splits.y_val, criterion
        )

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        val_pr_aucs.append(epoch_val_pr_auc)

        if epoch_val_loss < best_val_loss - 1e-5:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= train_config.patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    optimal_threshold, val_metrics, test_metrics = _evaluate_val_and_test(
        splits,
        predict_probabilities(model, splits.x_val),
        predict_probabilities(model, splits.x_test),
        train_config.min_recall_for_threshold,
    )

    return TrainingResult(
        model=model,
        best_epoch=best_epoch,
        optimal_threshold=optimal_threshold,
        train_losses=tuple(train_losses),
        val_losses=tuple(val_losses),
        val_pr_aucs=tuple(val_pr_aucs),
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )


def train_logistic_baseline(
    splits: DatasetSplits,
    random_state: int,
    min_recall_for_threshold: float = 0.0,
) -> BaselineResult:
    """Entraîne une Régression Logistique comme baseline linéaire de référence."""
    clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(splits.x_train, splits.y_train)

    val_probs = clf.predict_proba(splits.x_val)[:, 1].astype(np.float32)
    test_probs = clf.predict_proba(splits.x_test)[:, 1].astype(np.float32)
    optimal_threshold, val_metrics, test_metrics = _evaluate_val_and_test(
        splits, val_probs, test_probs, min_recall_for_threshold
    )

    return BaselineResult(
        optimal_threshold=optimal_threshold,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )
