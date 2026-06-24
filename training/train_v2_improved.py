"""
training/train_v2_improved.py

Trains the improved ANN (Model v2). This script demonstrates the
"hyperparameter tuning" requirement explicitly: it runs a small grid
search over dropout rate / learning rate as nested MLflow runs (so you
get multiple comparable runs in the MLflow UI), picks the best
configuration by validation accuracy, retrains it with EarlyStopping +
ReduceLROnPlateau for more epochs, evaluates on the held-out test set,
and registers the final model in the MLflow Model Registry.

Run from the project root (after train_v1_baseline.py):
    python training/train_v2_improved.py
"""

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import mlflow
import mlflow.tensorflow
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow import keras

from src.model import build_improved_model

CLASS_NAMES = ["Low Risk", "Medium Risk", "High Risk"]
TUNING_EPOCHS = 30
FINAL_EPOCHS = 100
BATCH_SIZE = 16

# Small hyperparameter grid -- kept intentionally small so it runs quickly,
# but still demonstrates a genuine tuning process with multiple MLflow runs.
HYPERPARAM_GRID = [
    {"dropout_rate": 0.2, "learning_rate": 0.001, "l2_reg": 0.0005},
    {"dropout_rate": 0.3, "learning_rate": 0.0005, "l2_reg": 0.001},
    {"dropout_rate": 0.4, "learning_rate": 0.0005, "l2_reg": 0.001},
    {"dropout_rate": 0.3, "learning_rate": 0.0001, "l2_reg": 0.002},
]


def load_data():
    X_train = np.load("data/processed/X_train.npy")
    y_train = np.load("data/processed/y_train.npy")
    X_val = np.load("data/processed/X_val.npy")
    y_val = np.load("data/processed/y_val.npy")
    X_test = np.load("data/processed/X_test.npy")
    y_test = np.load("data/processed/y_test.npy")
    return X_train, y_train, X_val, y_val, X_test, y_test


def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Greens", colorbar=False)
    plt.title("Confusion Matrix - Improved ANN (v2)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def run_tuning_trial(params, X_train, y_train, X_val, y_val, input_dim):
    with mlflow.start_run(run_name=f"tuning_trial_dr{params['dropout_rate']}_lr{params['learning_rate']}", nested=True):
        mlflow.log_params(params)
        mlflow.log_param("epochs", TUNING_EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)

        model = build_improved_model(input_dim=input_dim, num_classes=len(CLASS_NAMES), **params)
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=TUNING_EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=0,
        )
        best_val_acc = max(history.history["val_accuracy"])
        mlflow.log_metric("best_val_accuracy", best_val_acc)
        return best_val_acc


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    input_dim = X_train.shape[1]

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("mental_health_risk_prediction")

    with mlflow.start_run(run_name="improved_v2_parent"):
        mlflow.log_param("model_version", "v2_improved")
        mlflow.log_param("tuning_grid_size", len(HYPERPARAM_GRID))

        # --- Hyperparameter tuning phase (nested runs) ---
        print("Running hyperparameter tuning trials...")
        best_score, best_params = -1, None
        for params in HYPERPARAM_GRID:
            score = run_tuning_trial(params, X_train, y_train, X_val, y_val, input_dim)
            print(f"  {params} -> val_accuracy={score:.4f}")
            if score > best_score:
                best_score, best_params = score, params

        print(f"\nBest hyperparameters: {best_params} (val_accuracy={best_score:.4f})")
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_tuning_val_accuracy", best_score)

        # --- Final training with the best config, more epochs, callbacks ---
        mlflow.log_param("final_epochs", FINAL_EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("regularization", "dropout + L2 + batch_norm + early_stopping")

        model = build_improved_model(input_dim=input_dim, num_classes=len(CLASS_NAMES), **best_params)

        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
        ]

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=FINAL_EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=2,
        )

        for epoch in range(len(history.history["loss"])):
            mlflow.log_metric("train_loss", history.history["loss"][epoch], step=epoch)
            mlflow.log_metric("train_accuracy", history.history["accuracy"][epoch], step=epoch)
            mlflow.log_metric("val_loss", history.history["val_loss"][epoch], step=epoch)
            mlflow.log_metric("val_accuracy", history.history["val_accuracy"][epoch], step=epoch)

        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)

        mlflow.log_metric("test_loss", test_loss)
        mlflow.log_metric("test_accuracy", test_acc)
        mlflow.log_metric("test_macro_f1", report["macro avg"]["f1-score"])
        mlflow.log_metric("test_macro_precision", report["macro avg"]["precision"])
        mlflow.log_metric("test_macro_recall", report["macro avg"]["recall"])

        os.makedirs("results", exist_ok=True)
        cm_path = "results/confusion_matrix_v2.png"
        plot_confusion_matrix(y_test, y_pred, cm_path)
        mlflow.log_artifact(cm_path)

        # Log AND register the final model in the MLflow Model Registry
        mlflow.tensorflow.log_model(
            model,
            artifact_path="model",
            registered_model_name="mental_health_risk_ann",
        )
        os.makedirs("models", exist_ok=True)
        model.save("models/improved_v2.keras")

        print(f"\nModel v2 (improved) test accuracy: {test_acc:.4f}")
        print(f"Model v2 (improved) test macro F1: {report['macro avg']['f1-score']:.4f}")
        print("\nFull classification report:")
        print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))


if __name__ == "__main__":
    main()
