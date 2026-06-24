"""
training/evaluate.py

Loads both trained models (v1 baseline, v2 improved), evaluates them on
the same held-out test set, and writes a comparison report + chart.
This produces the "Comparison report" deliverable required by the
assignment.

Run from the project root, after both training scripts have completed:
    python training/evaluate.py
"""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from tensorflow import keras

CLASS_NAMES = ["Low Risk", "Medium Risk", "High Risk"]


def load_test_data():
    X_test = np.load("data/processed/X_test.npy")
    y_test = np.load("data/processed/y_test.npy")
    return X_test, y_test


def evaluate_model(model_path, X_test, y_test):
    model = keras.models.load_model(model_path)
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)
    return {
        "loss": loss,
        "accuracy": acc,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
    }


def main():
    X_test, y_test = load_test_data()

    v1_metrics = evaluate_model("models/baseline_v1.keras", X_test, y_test)
    v2_metrics = evaluate_model("models/improved_v2.keras", X_test, y_test)

    os.makedirs("results", exist_ok=True)

    # --- Comparison chart ---
    metrics_to_plot = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    v1_vals = [v1_metrics[m] for m in metrics_to_plot]
    v2_vals = [v2_metrics[m] for m in metrics_to_plot]

    x = np.arange(len(metrics_to_plot))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, v1_vals, width, label="Model v1 (Baseline)", color="#6699CC")
    ax.bar(x + width / 2, v2_vals, width, label="Model v2 (Improved)", color="#66BB6A")
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-score"])
    ax.set_ylim(0, 1)
    ax.set_title("Model v1 vs Model v2 - Test Set Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/model_comparison.png")
    plt.close(fig)

    # --- Markdown report ---
    improvement = v2_metrics["accuracy"] - v1_metrics["accuracy"]
    report_md = f"""# Model Comparison Report

## Test Set Results

| Metric | Model v1 (Baseline) | Model v2 (Improved) |
|---|---|---|
| Test Loss | {v1_metrics['loss']:.4f} | {v2_metrics['loss']:.4f} |
| Test Accuracy | {v1_metrics['accuracy']:.4f} | {v2_metrics['accuracy']:.4f} |
| Macro Precision | {v1_metrics['macro_precision']:.4f} | {v2_metrics['macro_precision']:.4f} |
| Macro Recall | {v1_metrics['macro_recall']:.4f} | {v2_metrics['macro_recall']:.4f} |
| Macro F1-score | {v1_metrics['macro_f1']:.4f} | {v2_metrics['macro_f1']:.4f} |

## Summary

Model v2 changed test accuracy by {improvement:+.4f} relative to Model v1.

**Model v1 (Baseline):** a single hidden layer (16 units), no regularization,
default Adam learning rate (0.001), trained for a fixed 50 epochs.

**Model v2 (Improved):** a deeper network (64 -> 32 -> 16 units) with Batch
Normalization, Dropout, and L2 weight regularization; the dropout rate,
learning rate, and L2 strength were chosen via a small hyperparameter
search (4 configurations, see MLflow nested runs under `improved_v2_parent`);
the final model was trained with EarlyStopping and ReduceLROnPlateau for
up to 100 epochs.

**Why no data augmentation or transfer learning:** both techniques are
designed for data with spatial/sequential structure (images, audio, text
sequences). Our dataset is tabular survey data, where there is no
meaningful pretrained model to transfer from and no valid way to
"augment" a row of categorical/numeric survey answers without changing its
meaning. Model v2's improvements therefore focus on the techniques that
are actually appropriate for this data: hyperparameter tuning, architecture
changes, and regularization.

See `results/confusion_matrix_v1.png`, `results/confusion_matrix_v2.png`,
and `results/model_comparison.png` for visual breakdowns.
"""

    with open("results/model_comparison.md", "w") as f:
        f.write(report_md)

    print(report_md)
    print("Saved comparison chart to results/model_comparison.png")
    print("Saved comparison report to results/model_comparison.md")


if __name__ == "__main__":
    main()
