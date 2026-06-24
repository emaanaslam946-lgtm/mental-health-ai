"""
training/train_v1_baseline.py

Trains the baseline ANN (Model v1) and logs everything to MLflow:
parameters, per-epoch metrics, final test metrics, a confusion matrix
artifact, and the trained model itself.

Run from the project root:
    python training/train_v1_baseline.py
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

from src.model import build_baseline_model

CLASS_NAMES = ["Low Risk", "Medium Risk", "High Risk"]
EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001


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
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix - Baseline ANN (v1)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    input_dim = X_train.shape[1]

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("mental_health_risk_prediction")

    with mlflow.start_run(run_name="baseline_v1"):
        mlflow.log_param("model_version", "v1_baseline")
        mlflow.log_param("architecture", "16 -> 3 (single hidden layer)")
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("learning_rate", LEARNING_RATE)
        mlflow.log_param("regularization", "none")
        mlflow.log_param("input_dim", input_dim)

        model = build_baseline_model(input_dim=input_dim, num_classes=len(CLASS_NAMES))

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            verbose=2,
        )

        # Log per-epoch metrics so MLflow shows full training curves
        for epoch in range(len(history.history["loss"])):
            mlflow.log_metric("train_loss", history.history["loss"][epoch], step=epoch)
            mlflow.log_metric("train_accuracy", history.history["accuracy"][epoch], step=epoch)
            mlflow.log_metric("val_loss", history.history["val_loss"][epoch], step=epoch)
            mlflow.log_metric("val_accuracy", history.history["val_accuracy"][epoch], step=epoch)

        # Final test set evaluation
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
        report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)

        mlflow.log_metric("test_loss", test_loss)
        mlflow.log_metric("test_accuracy", test_acc)
        mlflow.log_metric("test_macro_f1", report["macro avg"]["f1-score"])
        mlflow.log_metric("test_macro_precision", report["macro avg"]["precision"])
        mlflow.log_metric("test_macro_recall", report["macro avg"]["recall"])

        os.makedirs("results", exist_ok=True)
        cm_path = "results/confusion_matrix_v1.png"
        plot_confusion_matrix(y_test, y_pred, cm_path)
        mlflow.log_artifact(cm_path)

        # Save the model both to MLflow and to a local path the API can load
        mlflow.tensorflow.log_model(model, artifact_path="model")
        os.makedirs("models", exist_ok=True)
        model.save("models/baseline_v1.keras")

        print(f"\nModel v1 (baseline) test accuracy: {test_acc:.4f}")
        print(f"Model v1 (baseline) test macro F1: {report['macro avg']['f1-score']:.4f}")
        print("\nFull classification report:")
        print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))


if __name__ == "__main__":
    main()
