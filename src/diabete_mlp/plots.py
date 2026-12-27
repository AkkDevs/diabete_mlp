"""Fonctions de visualisation pures basées sur l'interface objet de Matplotlib et scikit-learn."""

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from diabete_mlp.metrics import BinaryMetrics
from diabete_mlp.train import TrainingResult


def plot_target_distribution(y: NDArray[np.int64]) -> tuple[Figure, Axes]:
    """Affiche la distribution binaire de la cible diabetes."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = (int(np.sum(y == 0)), int(np.sum(y == 1)))
    labels = ("Sain (0)", "Diabétique (1)")
    colors = ("#4C78A8", "#E45756")

    bars = ax.bar(labels, counts, color=colors, width=0.5)
    total = len(y)
    for bar, count in zip(bars, counts, strict=True):
        pct = 100.0 * count / total
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{count:,}\n({pct:.2f} %)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title("Distribution de la variable cible (données dédupliquées)")
    ax.set_ylabel("Nombre de patients")
    ax.set_ylim(0, max(counts) * 1.18)
    fig.tight_layout()
    return fig, ax


def plot_numeric_distributions(
    features: dict[str, NDArray[np.float32]],
    y: NDArray[np.int64],
) -> tuple[Figure, tuple[Axes, ...]]:
    """Compare les distributions des 4 variables numériques selon le statut diabétique."""
    fig, axes_grid = plt.subplots(2, 2, figsize=(11, 7))
    axes = tuple(axes_grid.ravel())
    mask_neg = y == 0
    mask_pos = y == 1

    for ax, (name, values) in zip(axes, features.items(), strict=True):
        ax.hist(values[mask_neg], bins=30, density=True, alpha=0.55, label="Sain (0)", color="#4C78A8")
        ax.hist(values[mask_pos], bins=30, density=True, alpha=0.60, label="Diabétique (1)", color="#E45756")
        ax.set_title(f"Distribution de {name}")
        ax.set_ylabel("Densité")
        ax.legend()

    fig.suptitle("Variables numériques par classe cible", fontsize=13)
    fig.tight_layout()
    return fig, axes


def plot_smoking_mnar_analysis(
    categories: Sequence[str],
    mean_ages: Sequence[float],
    diabetes_rates_pct: Sequence[float],
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Illustre le profil démographique et clinique de smoking_history (constat MNAR)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(categories))

    ax1.barh(x, mean_ages, color="#4C78A8")
    ax1.set_yticks(x)
    ax1.set_yticklabels(categories)
    ax1.set_xlabel("Âge moyen (ans)")
    ax1.set_title("Âge moyen par catégorie de tabagisme")

    ax2.barh(x, diabetes_rates_pct, color="#E45756")
    ax2.set_yticks(x)
    ax2.set_yticklabels(categories)
    ax2.set_xlabel("Taux de diabète (%)")
    ax2.set_title("Prévalence du diabète par catégorie")

    fig.tight_layout()
    return fig, (ax1, ax2)


def plot_learning_curves(result: TrainingResult, title: str = "Courbes d'apprentissage") -> tuple[Figure, tuple[Axes, Axes]]:
    """Trace train_loss / val_loss et val_pr_auc avec repère Early Stopping."""
    epochs = np.arange(1, len(result.train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, result.train_losses, label="Perte d'entraînement", color="#4C78A8", linewidth=2)
    ax1.plot(epochs, result.val_losses, label="Perte de validation", color="#E45756", linewidth=2)
    ax1.axvline(result.best_epoch, color="#54A24B", linestyle="--", label=f"Meilleure époque ({result.best_epoch})")
    ax1.set_title(f"{title} — Perte BCE")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Perte BCE sur logits")
    ax1.legend()
    ax1.grid(alpha=0.25)

    ax2.plot(epochs, result.val_pr_aucs, label="PR-AUC (Validation)", color="#F58518", linewidth=2)
    ax2.axvline(result.best_epoch, color="#54A24B", linestyle="--", label=f"Meilleure époque ({result.best_epoch})")
    ax2.set_title(f"{title} — PR-AUC Validation")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("PR-AUC")
    ax2.legend()
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig, (ax1, ax2)


def plot_pr_curves(
    y_true: NDArray[np.int64],
    baseline_probs: NDArray[np.float32],
    mlp_probs: NDArray[np.float32],
    baseline_metrics: BinaryMetrics,
    mlp_metrics: BinaryMetrics,
) -> tuple[Figure, Axes]:
    """Compare les courbes Précision-Rappel de la Baseline et du MLP final via scikit-learn."""
    fig, ax = plt.subplots(figsize=(7, 5))
    disp_base = PrecisionRecallDisplay.from_predictions(
        y_true,
        baseline_probs,
        ax=ax,
        curve_kwargs={"color": "#72B7B2", "linewidth": 2},
    )
    if disp_base.line_ is not None:
        disp_base.line_.set_label(f"Régression logistique (PR-AUC = {baseline_metrics.pr_auc:.4f})")

    disp_mlp = PrecisionRecallDisplay.from_predictions(
        y_true,
        mlp_probs,
        ax=ax,
        curve_kwargs={"color": "#4C78A8", "linewidth": 2.2},
    )
    if disp_mlp.line_ is not None:
        disp_mlp.line_.set_label(f"PMC final (PR-AUC = {mlp_metrics.pr_auc:.4f})")
    ax.scatter(
        [mlp_metrics.recall],
        [mlp_metrics.precision],
        color="#E45756",
        zorder=5,
        s=70,
        label=f"Seuil retenu τ={mlp_metrics.threshold:.3f} (R={mlp_metrics.recall:.2f}, P={mlp_metrics.precision:.2f})",
    )

    ax.set_title("Courbe Précision-Rappel (jeu de Test)")
    ax.set_xlabel("Rappel (classe positive : 1)")
    ax.set_ylabel("Précision (classe positive : 1)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig, ax


def plot_confusion_matrix(metrics: BinaryMetrics, title: str = "Matrice de confusion (Test)") -> tuple[Figure, Axes]:
    """Affiche la matrice de confusion via ConfusionMatrixDisplay de scikit-learn."""
    matrix = np.array([[metrics.tn, metrics.fp], [metrics.fn, metrics.tp]])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=("Sain (0)", "Diabétique (1)"),
    )
    display.plot(ax=ax, cmap="Blues", colorbar=True, values_format=",d")
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def plot_permutation_importance(
    importances: Sequence[tuple[str, float]],
) -> tuple[Figure, Axes]:
    """Affiche les variables métier classées par baisse moyenne de PR-AUC."""
    ordered = tuple(reversed(importances))
    names = [name for name, _ in ordered]
    scores = [score for _, score in ordered]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(names, scores, color="#4C78A8")
    ax.set_xlabel("Baisse moyenne de PR-AUC après permutation")
    ax.set_title("Importance des variables par permutation groupée (Validation)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig, ax
