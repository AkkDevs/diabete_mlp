"""Entraînement du MLP PyTorch (Early Stopping, courbes) et baseline Régression Logistique."""

import copy
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from diabete_mlp.metrics import BinaryMetrics, compute_binary_metrics, find_optimal_threshold, logits_to_probs
from diabete_mlp.model import DiabetesMLP, MLPConfig, predict_probabilities
from diabete_mlp.preprocessing import DatasetSplits


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Hyperparamètres immuables d'entraînement."""

    batch_size: int = 256
    max_epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    pos_weight: float | None = None
    min_recall_for_threshold: float = 0.0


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


def _evaluate_loss(
    model: DiabetesMLP,
    x_tensor: Tensor,
    y_tensor: Tensor,
    criterion: nn.Module,
) -> float:
    model.eval()
    with torch.inference_mode():
        logits = model(x_tensor)
        loss = criterion(logits, y_tensor)
    return float(loss.item())


def train_mlp(
    splits: DatasetSplits,
    mlp_config: MLPConfig,
    train_config: TrainingConfig,
    random_state: int,
) -> TrainingResult:
    """Entraîne un DiabetesMLP sur CPU avec Early Stopping et retourne les courbes + métriques."""
    torch.manual_seed(random_state)

    x_train_t = torch.from_numpy(np.array(splits.x_train, dtype=np.float32, copy=True))
    y_train_t = torch.from_numpy(np.array(splits.y_train, dtype=np.float32, copy=True))
    x_val_t = torch.from_numpy(np.array(splits.x_val, dtype=np.float32, copy=True))
    y_val_t = torch.from_numpy(np.array(splits.y_val, dtype=np.float32, copy=True))

    generator = torch.Generator().manual_seed(random_state)
    loader = DataLoader(
        TensorDataset(x_train_t, y_train_t),
        batch_size=train_config.batch_size,
        shuffle=True,
        generator=generator,
    )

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
        batch_loss_sum = 0.0
        sample_count = 0

        for x_batch, y_batch in loader:
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            batch_size_actual = int(x_batch.size(0))
            batch_loss_sum += float(loss.item()) * batch_size_actual
            sample_count += batch_size_actual

        epoch_train_loss = batch_loss_sum / sample_count
        epoch_val_loss = _evaluate_loss(model, x_val_t, y_val_t, criterion)

        val_probs = predict_probabilities(model, splits.x_val)
        val_metrics_epoch = compute_binary_metrics(splits.y_val, val_probs, threshold=0.5)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        val_pr_aucs.append(val_metrics_epoch.pr_auc)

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

    best_val_probs = predict_probabilities(model, splits.x_val)
    optimal_threshold = find_optimal_threshold(
        splits.y_val,
        best_val_probs,
        min_recall=train_config.min_recall_for_threshold,
    )
    val_metrics = compute_binary_metrics(splits.y_val, best_val_probs, threshold=optimal_threshold)

    test_probs = predict_probabilities(model, splits.x_test)
    test_metrics = compute_binary_metrics(splits.y_test, test_probs, threshold=optimal_threshold)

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
    optimal_threshold = find_optimal_threshold(
        splits.y_val,
        val_probs,
        min_recall=min_recall_for_threshold,
    )
    val_metrics = compute_binary_metrics(splits.y_val, val_probs, threshold=optimal_threshold)

    test_probs = clf.predict_proba(splits.x_test)[:, 1].astype(np.float32)
    test_metrics = compute_binary_metrics(splits.y_test, test_probs, threshold=optimal_threshold)

    return BaselineResult(
        optimal_threshold=optimal_threshold,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )
