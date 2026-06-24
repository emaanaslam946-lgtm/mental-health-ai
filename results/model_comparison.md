# Model Comparison Report

## Test Set Results

| Metric | Model v1 (Baseline) | Model v2 (Improved) |
|---|---|---|
| Test Loss | 0.3830 | 0.4102 |
| Test Accuracy | 0.8281 | 0.8477 |
| Macro Precision | 0.8297 | 0.8503 |
| Macro Recall | 0.8268 | 0.8464 |
| Macro F1-score | 0.8232 | 0.8437 |

## Summary

Model v2 changed test accuracy by +0.0195 relative to Model v1.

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
