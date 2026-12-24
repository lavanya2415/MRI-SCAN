"""
Phase 5: Model Evaluation on Unseen Test Data
---------------------------------------------
<<<<<<< HEAD
This script:
1. Loads the trained model (models/brain_mri_model.keras) and class names.
2. Evaluates ONLY on the unseen test split (X_test, y_test).
3. Computes Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
4. Identifies False Positives and False Negatives for each class.
5. Saves results to models/evaluation_results.json and confusion_matrix.png.
=======
Evaluates models/brain_mri_model.keras on the unseen test split
and saves models/evaluation_results.json and confusion_matrix.png.
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from preprocessing import (
    DATASET_DIR,
    IMAGE_SIZE,
    MODELS_DIR,
    RANDOM_STATE,
    load_and_preprocess_dataset,
    split_dataset,
)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: Path):
<<<<<<< HEAD
    """Plot and save confusion matrix using Matplotlib."""
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

=======
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Confusion Matrix (Unseen Test Set)",
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
<<<<<<< HEAD
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix plot to {save_path}")
=======
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)


def main():
    model_path = MODELS_DIR / "brain_mri_model.keras"
    if not model_path.exists():
<<<<<<< HEAD
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run python src/train.py first."
        )

    print("Loading trained model...")
    model = tf.keras.models.load_model(model_path)

    print("Loading unseen test set...")
    X, y, class_names, _ = load_and_preprocess_dataset(DATASET_DIR, IMAGE_SIZE)
    _, _, X_test, _, _, y_test = split_dataset(X, y, random_state=RANDOM_STATE)

    print(f"Evaluating on {len(X_test)} unseen test images...")
=======
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run python src/train.py first.")

    model = tf.keras.models.load_model(model_path)
    X, y, class_names, _ = load_and_preprocess_dataset(DATASET_DIR, IMAGE_SIZE)
    _, _, X_test, _, _, y_test = split_dataset(X, y, random_state=RANDOM_STATE)

>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, average=None, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

<<<<<<< HEAD
    # Calculate False Positives (FP) and False Negatives (FN) per class
=======
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
    per_class_metrics = {}
    for idx, cls in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        tn = int(cm.sum() - (tp + fp + fn))
        per_class_metrics[cls] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1_score": round(float(f1[idx]), 4),
            "support": int(support[idx]),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
        }

<<<<<<< HEAD
    print(f"\nTest Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    results = {
        "test_samples": int(len(X_test)),
        "accuracy": round(accuracy, 4),
        "class_names": class_names,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "limitations": [
            "Research and radiologist assistance prototype only; NOT for medical diagnosis.",
            "Trained on 2D slice images without patient-level IDs.",
            "Performance depends on image quality matching the training dataset.",
        ],
    }

    results_path = MODELS_DIR / "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation results to {results_path}")

    plot_confusion_matrix(cm, class_names, MODELS_DIR / "confusion_matrix.png")
    print("Phase 5 complete!")
=======
    print(f"Test Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    with open(MODELS_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "test_samples": int(len(X_test)),
            "accuracy": round(accuracy, 4),
            "class_names": class_names,
            "per_class_metrics": per_class_metrics,
            "confusion_matrix": cm.tolist(),
            "limitations": [
                "Research and radiologist assistance prototype only; NOT for medical diagnosis.",
                "Trained on 2D slice images without patient-level IDs.",
                "Performance depends on image quality matching the training dataset.",
            ],
        }, f, indent=2)

    plot_confusion_matrix(cm, class_names, MODELS_DIR / "confusion_matrix.png")
    print("Evaluation complete!")
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)


if __name__ == "__main__":
    main()
