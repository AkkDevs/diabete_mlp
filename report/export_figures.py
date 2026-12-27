"""Exporte de manière reproductible toutes les figures du rapport depuis `src/diabete_mlp`."""

from collections import defaultdict
from pathlib import Path

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from diabete_mlp.config import load_config
from diabete_mlp.interpretation import InterpretationMetadata
from diabete_mlp.model import load_model_artifacts
from diabete_mlp.plots import (
    plot_confusion_matrix,
    plot_learning_curves,
    plot_numeric_distributions,
    plot_permutation_importance,
    plot_pr_curves,
    plot_smoking_mnar_analysis,
    plot_target_distribution,
)
from diabete_mlp.preprocessing import LabeledRecord, load_unique_records, prepare_datasets
from diabete_mlp.train import (
    TrainingConfig,
    evaluate_mlp_on_test,
    train_logistic_baseline,
    train_mlp,
)


def _save_figure(fig: Figure, output_path: Path, dpi: int = 300) -> None:
    """Enregistre une figure Matplotlib en haute résolution et libère la mémoire."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _extract_eda_arrays(
    records: tuple[LabeledRecord, ...],
) -> tuple[
    NDArray[np.int64],
    dict[str, NDArray[np.float32]],
    tuple[str, ...],
    tuple[float, ...],
    tuple[float, ...],
]:
    """Prépare les vecteurs EDA sans muter les enregistrements source."""
    y_all = np.fromiter((label for _, label in records), dtype=np.int64, count=len(records))
    numeric_features: dict[str, NDArray[np.float32]] = {
        "age": np.fromiter((p.age for p, _ in records), dtype=np.float32, count=len(records)),
        "bmi": np.fromiter((p.bmi for p, _ in records), dtype=np.float32, count=len(records)),
        "HbA1c_level": np.fromiter(
            (p.HbA1c_level for p, _ in records), dtype=np.float32, count=len(records)
        ),
        "blood_glucose_level": np.fromiter(
            (p.blood_glucose_level for p, _ in records), dtype=np.float32, count=len(records)
        ),
    }

    grouped: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for patient, label in records:
        grouped[patient.smoking_history].append((patient.age, label))

    ordered = sorted(
        (
            (
                cat,
                float(np.mean([age for age, _ in items])),
                100.0 * float(np.mean([lbl for _, lbl in items])),
            )
            for cat, items in grouped.items()
        ),
        key=lambda item: item[2],
    )
    categories = tuple(cat for cat, _, _ in ordered)
    mean_ages = tuple(age for _, age, _ in ordered)
    diabetes_rates = tuple(rate for _, _, rate in ordered)
    return y_all, numeric_features, categories, mean_ages, diabetes_rates


def _plot_test_probability_distribution(
    y_test: NDArray[np.int64],
    probs: NDArray[np.float32],
    threshold: float,
) -> Figure:
    """Trace la distribution des probabilités prédites par classe avec le seuil retenu."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    mask_neg = y_test == 0
    mask_pos = y_test == 1
    bins = np.linspace(0.0, 1.0, 41).tolist()

    ax.hist(
        probs[mask_neg],
        bins=bins,
        density=True,
        alpha=0.55,
        color="#4C78A8",
        label="Sain (0)",
    )
    ax.hist(
        probs[mask_pos],
        bins=bins,
        density=True,
        alpha=0.60,
        color="#E45756",
        label="Diabétique (1)",
    )
    ax.axvline(
        threshold,
        color="#2CA02C",
        linestyle="--",
        linewidth=2.2,
        label=f"Seuil optimal τ = {threshold:.4f}",
    )
    ax.set_title("Distribution des probabilités prédites sur le jeu de Test (PMC-S)")
    ax.set_xlabel("Probabilité estimée de diabète")
    ax.set_ylabel("Densité")
    ax.set_yscale("log")
    ax.legend(loc="upper center", bbox_to_anchor=(0.68, 0.97), framealpha=0.95)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def main() -> None:
    """Génère les 7 figures PNG dans `report/figures/` et affiche les métriques clés."""
    config = load_config()
    figures_dir = Path("report/figures")

    records = load_unique_records(config.data_path)
    y_all, numeric_features, categories, mean_ages, diabetes_rates = _extract_eda_arrays(records)

    fig_target, _ = plot_target_distribution(y_all)
    _save_figure(fig_target, figures_dir / "01_target_distribution.png")

    fig_num, _ = plot_numeric_distributions(numeric_features, y_all)
    _save_figure(fig_num, figures_dir / "02_numeric_distributions.png")

    fig_smoking, _ = plot_smoking_mnar_analysis(categories, mean_ages, diabetes_rates)
    _save_figure(fig_smoking, figures_dir / "03_smoking_mnar.png")

    splits = prepare_datasets(config)
    saved_model, saved_threshold = load_model_artifacts(config.weights_path, config.meta_path)
    interp = InterpretationMetadata.from_json(config.interpretation_path)

    train_cfg = TrainingConfig.from_project_config(config)
    train_res = train_mlp(splits, saved_model.config, train_cfg, config.random_state)
    fig_curves, _ = plot_learning_curves(train_res, title="PMC-S (32, 16) Leaky ReLU")
    _save_figure(fig_curves, figures_dir / "04_learning_curves.png")

    baseline = train_logistic_baseline(
        splits, config.random_state, min_recall_for_threshold=config.min_recall
    )
    mlp_probs, mlp_test_metrics = evaluate_mlp_on_test(saved_model, splits, saved_threshold)

    fig_pr, _ = plot_pr_curves(
        splits.y_test,
        baseline.test_probs,
        mlp_probs,
        baseline.test_metrics,
        mlp_test_metrics,
    )
    _save_figure(fig_pr, figures_dir / "05_pr_curves.png")

    fig_cm, _ = plot_confusion_matrix(mlp_test_metrics, title="Matrice de confusion — PMC-S (Test)")
    _save_figure(fig_cm, figures_dir / "06_confusion_matrix.png")

    fig_perm, _ = plot_permutation_importance(interp.permutation_importances)
    _save_figure(fig_perm, figures_dir / "07_permutation_importance.png")

    fig_prob = _plot_test_probability_distribution(splits.y_test, mlp_probs, saved_threshold)
    _save_figure(fig_prob, figures_dir / "08_test_probability_distribution.png")

    print(f"Unique records: {len(records)} | Positives: {int(np.sum(y_all))}")
    print(
        f"Splits: train={len(splits.y_train)}, val={len(splits.y_val)}, test={len(splits.y_test)}"
    )
    print(f"MLP best_epoch={train_res.best_epoch}, epochs_ran={len(train_res.train_losses)}")
    print(
        f"Baseline Test: PR-AUC={baseline.test_metrics.pr_auc:.4f}, "
        f"F1={baseline.test_metrics.f1:.4f}, R={baseline.test_metrics.recall:.4f}, "
        f"P={baseline.test_metrics.precision:.4f}, ROC-AUC={baseline.test_metrics.roc_auc:.4f}, "
        f"Acc={baseline.test_metrics.accuracy:.4f}, τ={baseline.optimal_threshold:.4f}"
    )
    print(
        f"MLP-S Test:    PR-AUC={mlp_test_metrics.pr_auc:.4f}, "
        f"F1={mlp_test_metrics.f1:.4f}, R={mlp_test_metrics.recall:.4f}, "
        f"P={mlp_test_metrics.precision:.4f}, ROC-AUC={mlp_test_metrics.roc_auc:.4f}, "
        f"Acc={mlp_test_metrics.accuracy:.4f}, τ={saved_threshold:.4f}"
    )


if __name__ == "__main__":
    main()
