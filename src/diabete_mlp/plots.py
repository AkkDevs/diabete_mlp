"""Fonctions de visualisation pures basées sur l'interface objet de Matplotlib."""

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import precision_recall_curve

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
) -> tuple[Figure, NDArray[np.object_]]:
    """Compare les distributions des 4 variables numériques selon le statut diabétique."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    mask_neg = y == 0
    mask_pos = y == 1

    for ax, (name, values) in zip(axes.ravel(), features.items(), strict=True):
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

    ax1.plot(epochs, result.train_losses, label="Train loss", color="#4C78A8", linewidth=2)
    ax1.plot(epochs, result.val_losses, label="Validation loss", color="#E45756", linewidth=2)
    ax1.axvline(result.best_epoch, color="#54A24B", linestyle="--", label=f"Best epoch ({result.best_epoch})")
    ax1.set_title(f"{title} — Perte BCE")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCEWithLogitsLoss")
    ax1.legend()
    ax1.grid(alpha=0.25)

    ax2.plot(epochs, result.val_pr_aucs, label="Validation PR-AUC", color="#F58518", linewidth=2)
    ax2.axvline(result.best_epoch, color="#54A24B", linestyle="--", label=f"Best epoch ({result.best_epoch})")
    ax2.set_title(f"{title} — PR-AUC Validation")
    ax2.set_xlabel("Epoch")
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
    """Compare les courbes Précision-Rappel de la Baseline et du MLP final."""
    p_base, r_base, _ = precision_recall_curve(y_true, baseline_probs)
    p_mlp, r_mlp, _ = precision_recall_curve(y_true, mlp_probs)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(r_base, p_base, label=f"Baseline LogReg (PR-AUC = {baseline_metrics.pr_auc:.4f})", color="#72B7B2", linewidth=2)
    ax.plot(r_mlp, p_mlp, label=f"MLP final (PR-AUC = {mlp_metrics.pr_auc:.4f})", color="#4C78A8", linewidth=2.2)

    ax.scatter(
        [mlp_metrics.recall],
        [mlp_metrics.precision],
        color="#E45756",
        zorder=5,
        s=70,
        label=f"Seuil retenu τ={mlp_metrics.threshold:.3f} (R={mlp_metrics.recall:.2f}, P={mlp_metrics.precision:.2f})",
    )

    ax.set_title("Courbe Précision-Rappel (jeu de Test)")
    ax.set_xlabel("Rappel (Sensibilité)")
    ax.set_ylabel("Précision")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig, ax


def plot_confusion_matrix(metrics: BinaryMetrics, title: str = "Matrice de confusion (Test)") -> tuple[Figure, Axes]:
    """Affiche la matrice de confusion à partir des compteurs BinaryMetrics."""
    matrix = np.array([[metrics.tn, metrics.fp], [metrics.fn, metrics.tp]])
    labels = (("VN", "FP"), ("FN", "VP"))

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    threshold_color = matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            color = "white" if val > threshold_color else "black"
            ax.text(j, i, f"{labels[i][j]}\n{val:,}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    ax.set_xticks((0, 1))
    ax.set_yticks((0, 1))
    ax.set_xticklabels(("Prédit Sain (0)", "Prédit Diabétique (1)"))
    ax.set_yticklabels(("Réel Sain (0)", "Réel Diabétique (1)"))
    ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def plot_permutation_importance(
    importances: Sequence[tuple[str, float]],
    top_n: int = 10,
) -> tuple[Figure, Axes]:
    """Affiche les variables les plus influentes par baisse de PR-AUC."""
    top = tuple(reversed(importances[:top_n]))
    names = [name for name, _ in top]
    scores = [score for _, score in top]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(names, scores, color="#4C78A8")
    ax.set_xlabel("Baisse moyenne de PR-AUC après permutation")
    ax.set_title(f"Top {len(top)} variables par importance de permutation (Validation)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig, ax
