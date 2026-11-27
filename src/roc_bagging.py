"""Train and compare BaggingClassifier and RandomForestClassifier with ROC-AUC analysis.

Evaluates both ensemble models on the held-out stratified test set:
- Plots one-vs-rest (OvR) ROC curves for all 22 crop classes plus micro-average ROC.
- Computes and plots confusion matrices (CSV and heatmap PNG).
- Computes Accuracy, Macro-F1, Macro-AUC (OvR) and misclassified count.
- Exports metrics to reports/roc_bagging_metrics.json and prints a comparison table.

Run from project root:
    python src/roc_bagging.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure src/ is on sys.path for direct script execution
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier

from data_validation import FEATURES, TARGET, load_data, validate_dataframe
from train_model import split_data

ROOT = SRC_DIR.parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare BaggingClassifier and RandomForestClassifier with ROC-AUC curves."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "Crop_recommendation.csv",
        help="Path to the crop dataset CSV (default: data/Crop_recommendation.csv)",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=ROOT / "reports",
        help="Directory to save report metrics and figures (default: reports)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/test split and classifiers (default: 42)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset for held-out test split (default: 0.2)",
    )
    return parser.parse_args()


def plot_multiclass_roc(
    classes: list[str],
    y_test_bin: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    output_path: Path,
) -> float:
    """Plot one-vs-rest ROC curves for all classes plus micro-average curve."""
    n_classes = len(classes)
    fpr: dict[str | int, np.ndarray] = {}
    tpr: dict[str | int, np.ndarray] = {}
    roc_auc: dict[str | int, float] = {}

    # Compute micro-average curve across all binary decisions
    fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_proba.ravel())
    roc_auc["micro"] = float(auc(fpr["micro"], tpr["micro"]))

    # Per-class ROC curves
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
        roc_auc[i] = float(auc(fpr[i], tpr[i]))

    # Plot
    fig, ax = plt.subplots(figsize=(11, 8.5))

    # Micro-average curve
    ax.plot(
        fpr["micro"],
        tpr["micro"],
        label=f"micro-average (AUC = {roc_auc['micro']:.4f})",
        color="#16587B",
        linestyle=":",
        linewidth=3.0,
    )

    # Random-guess diagonal
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random guess (AUC = 0.5000)")

    # Colors for individual crop classes
    cmap = plt.get_cmap("tab20", n_classes)
    for i, class_name in enumerate(classes):
        color = cmap(i % 20)
        ax.plot(
            fpr[i],
            tpr[i],
            lw=1.2,
            alpha=0.75,
            color=color,
            label=f"{class_name} (AUC = {roc_auc[i]:.3f})",
        )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=11, fontweight="medium")
    ax.set_ylabel("True Positive Rate", fontsize=11, fontweight="medium")
    ax.set_title(
        f"One-vs-Rest ROC Curves: {model_name}\nMicro-average AUC: {roc_auc['micro']:.4f}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(
        loc="lower right",
        fontsize=7.5,
        ncol=2,
        frameon=True,
        facecolor="#FAF7F0",
        edgecolor="#84B3CE",
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return roc_auc["micro"]


def plot_confusion_heatmap(
    cm_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot and save confusion matrix heatmap."""
    n = len(cm_df)
    size = max(7, 0.45 * n + 2.5)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))

    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_xlabel("Predicted crop", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual crop", fontsize=11, fontweight="bold")
    ax.set_title(f"Confusion Matrix: {model_name}", fontsize=13, fontweight="bold", pad=12)
    plt.setp(ax.get_xticklabels(), rotation=90, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_roc_bagging(
    data_path: Path,
    reports_dir: Path,
    seed: int = 42,
    test_size: float = 0.2,
) -> dict:
    reports_dir = Path(reports_dir)
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading and validating dataset from: {data_path}")
    df, quality_report = validate_dataframe(load_data(data_path))
    X_train, X_test, y_train, y_test = split_data(df, test_size=test_size, seed=seed)

    classes = sorted(str(c) for c in df[TARGET].unique())
    y_test_bin = label_binarize(y_test, classes=classes)
    total_test = len(y_test)

    print(f"Dataset: {len(df)} rows across {len(classes)} crop classes")
    print(f"Stratified split: {len(X_train)} training rows, {total_test} test rows (seed={seed})")

    # Models definition per requirements
    models = {
        "bagging": (
            "BaggingClassifier",
            BaggingClassifier(
                estimator=DecisionTreeClassifier(random_state=seed),
                n_estimators=300,
                random_state=seed,
                n_jobs=-1,
            ),
        ),
        "random_forest": (
            "RandomForestClassifier",
            RandomForestClassifier(
                n_estimators=300,
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    }

    results = {}

    for slug, (display_name, clf) in models.items():
        print(f"\nTraining {display_name} (300 estimators)...")
        clf.fit(X_train, y_train)

        # Predictions & Probabilities on test set
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)

        # 1. ROC curves and AUC
        roc_fig_path = figures_dir / f"roc_{slug}.png"
        micro_auc = plot_multiclass_roc(
            classes=classes,
            y_test_bin=y_test_bin,
            y_proba=y_proba,
            model_name=display_name,
            output_path=roc_fig_path,
        )

        # 2. Confusion matrix (CSV & Heatmap)
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        cm_df = pd.DataFrame(cm, index=classes, columns=classes)
        cm_csv_path = reports_dir / f"confusion_matrix_{slug}.csv"
        cm_df.to_csv(cm_csv_path)

        cm_fig_path = figures_dir / f"confusion_{slug}.png"
        plot_confusion_heatmap(cm_df, model_name=display_name, output_path=cm_fig_path)

        # 3. Compute metrics
        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        macro_auc = float(
            roc_auc_score(
                y_test_bin,
                y_proba,
                multi_class="ovr",
                average="macro",
            )
        )
        misclassified = int((y_test != y_pred).sum())

        results[display_name] = {
            "model_slug": slug,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "macro_auc": macro_auc,
            "micro_auc": micro_auc,
            "misclassified_count": misclassified,
            "total_test_samples": total_test,
            "figures": {
                "roc_curve": str(roc_fig_path.relative_to(ROOT)),
                "confusion_heatmap": str(cm_fig_path.relative_to(ROOT)),
            },
            "confusion_matrix_csv": str(cm_csv_path.relative_to(ROOT)),
        }

    # Save metrics to JSON
    metrics_json_path = reports_dir / "roc_bagging_metrics.json"
    metrics_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved metrics to: {metrics_json_path}")

    # Print comparison table
    print("\n" + "=" * 82)
    print("MODEL COMPARISON ON TEST SET (Stratified 80/20 split, seed=42)")
    print("=" * 82)
    print(
        f"{'Model':<24} {'Accuracy':<12} {'Macro-F1':<12} {'Macro-AUC':<12} {'Micro-AUC':<12} {'Misclassified'}"
    )
    print("-" * 82)
    for model_name, m in results.items():
        mis_str = f"{m['misclassified_count']} / {m['total_test_samples']}"
        print(
            f"{model_name:<24} {m['accuracy']:<12.4f} {m['macro_f1']:<12.4f} {m['macro_auc']:<12.4f} {m['micro_auc']:<12.4f} {mis_str}"
        )
    print("=" * 82 + "\n")

    return results


def main():
    args = parse_args()
    run_roc_bagging(
        data_path=args.data,
        reports_dir=args.reports_dir,
        seed=args.seed,
        test_size=args.test_size,
    )


if __name__ == "__main__":
    main()
