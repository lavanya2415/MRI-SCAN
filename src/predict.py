"""
Phase 6: Prediction Module for Brain MRI Review Assistant
---------------------------------------------------------
Provides the reusable `predict_mri(image_path)` function for Member 2's
Streamlit application.
"""

import json
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "brain_mri_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.75

# Cache model and class names in memory so repeated calls in Streamlit are fast
_MODEL = None
_CLASS_NAMES = None


def _load_artifacts():
    """Load the trained Keras model and class names once."""
    global _MODEL, _CLASS_NAMES
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run python src/train.py first."
            )
        _MODEL = tf.keras.models.load_model(MODEL_PATH)

    if _CLASS_NAMES is None:
        if not CLASS_NAMES_PATH.exists():
            raise FileNotFoundError(
                f"Class names not found at {CLASS_NAMES_PATH}. Run python src/preprocessing.py first."
            )
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            _CLASS_NAMES = json.load(f)

    return _MODEL, _CLASS_NAMES


def preprocess_single_image(image_path: str | Path, image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Apply the exact same preprocessing used during training."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not decode image (corrupted or unsupported format): {path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, image_size, interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
<<<<<<< HEAD
    return np.expand_dims(img, axis=0)  # Shape: (1, 224, 224, 3)
=======
    return np.expand_dims(img, axis=0)
>>>>>>> 3c4265d (fixed visualizations on banners)


def predict_mri(image_path: str | Path) -> dict:
    """
    Predict the class of a single Brain MRI slice and flag it for radiologist review.
<<<<<<< HEAD

    Args:
        image_path: Path to the MRI image file.

    Returns:
        dict containing predicted_class, model_score, review_flag, all_class_scores, and metadata.
=======
>>>>>>> 3c4265d (fixed visualizations on banners)
    """
    model, class_names = _load_artifacts()
    input_tensor = preprocess_single_image(image_path)

    probabilities = model.predict(input_tensor, verbose=0)[0]
    pred_idx = int(np.argmax(probabilities))
    predicted_class = class_names[pred_idx]
    model_score = float(probabilities[pred_idx])

<<<<<<< HEAD
    # Flag for radiologist review if an abnormality is predicted or confidence is low
=======
>>>>>>> 3c4265d (fixed visualizations on banners)
    review_flag = (predicted_class != "notumor") or (model_score < CONFIDENCE_THRESHOLD)

    all_class_scores = {
        cls: round(float(prob), 4) for cls, prob in zip(class_names, probabilities)
    }

    return {
        "predicted_class": predicted_class,
        "model_score": round(model_score, 4),
        "review_flag": review_flag,
        "all_class_scores": all_class_scores,
        "metadata": {
            "image_path": str(image_path),
            "input_size": list(IMAGE_SIZE),
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "disclaimer": "Research and radiologist assistance prototype only; NOT a medical diagnosis.",
        },
    }
<<<<<<< HEAD


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path_to_mri_image>")
    else:
        result = predict_mri(sys.argv[1])
        print(json.dumps(result, indent=2))
=======
>>>>>>> 3c4265d (fixed visualizations on banners)
