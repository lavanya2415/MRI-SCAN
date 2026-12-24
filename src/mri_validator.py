"""
Stage 1: Strict Person Detection & Brain MRI Image Validator
------------------------------------------------------------
Pipeline order:
1. Person Detection (OpenCV Haar Cascade Face + HOG People Detector)
2. Brain MRI vs Non-MRI Check (Color saturation + MobileNetV2 ImageNet)
3. Image Quality Check (Resolution + Blur)
"""

from pathlib import Path
import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    decode_predictions,
    preprocess_input,
)

_VALIDATOR_MODEL = None
_Cascade = getattr(cv2, "CascadeClassifier", None)
_haarcascades = getattr(getattr(cv2, "data", None), "haarcascades", "")
_FACE_CASCADE = (
    _Cascade(_haarcascades + "haarcascade_frontalface_default.xml")
    if (_Cascade and _haarcascades)
    else None
)
_PROFILE_CASCADE = (
    _Cascade(_haarcascades + "haarcascade_profileface.xml")
    if (_Cascade and _haarcascades)
    else None
)
_HOG_CLS = getattr(cv2, "HOGDescriptor", None)
_HOG = _HOG_CLS() if _HOG_CLS else None
if _HOG is not None and hasattr(_HOG_CLS, "getDefaultPeopleDetector"):
    _HOG.setSVMDetector(_HOG_CLS.getDefaultPeopleDetector())


def _get_validator_model():
    global _VALIDATOR_MODEL
    if _VALIDATOR_MODEL is None:
        _VALIDATOR_MODEL = MobileNetV2(weights="imagenet")
    return _VALIDATOR_MODEL


def _detect_person(img: np.ndarray, gray: np.ndarray) -> bool:
    """Detect human faces (selfies/portraits), skin tones, or full/upper bodies."""
    # 1. Frontal & profile face detection (if OpenCV CascadeClassifier is available)
    if _FACE_CASCADE is not None and not _FACE_CASCADE.empty():
        faces = _FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
        )
        if len(faces) > 0:
            return True

    if _PROFILE_CASCADE is not None and not _PROFILE_CASCADE.empty():
        profiles = _PROFILE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
        )
        if len(profiles) > 0:
            return True

    # 2. HOG full-body person detection
    h, w = img.shape[:2]
    if _HOG is not None and w >= 64 and h >= 128:
        rects, weights = _HOG.detectMultiScale(
            img, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        if len(rects) > 0 and any(wt > 0.6 for wt in weights):
            return True

    # 3. Skin-tone / non-grayscale check in YCrCb (catches selfies even if Haar is unavailable)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
    if float(np.mean(skin_mask)) > 0.08:
        return True

    return False


def validate_mri_image(image_path: str | Path) -> dict:
    """
    Validate uploaded image in strict order:
    1. Decode & resolution check
    2. Person detection (rejects selfies / human photos immediately)
    3. Non-MRI check (color saturation + MobileNetV2 ImageNet)
    4. Image quality check (blur)
    """
    path = Path(image_path)
    if not path.exists():
        return {"status": "invalid", "is_valid_mri": False, "person_detected": False, "reason": "File not found."}

    img = cv2.imread(str(path))
    if img is None:
        return {
            "status": "invalid",
            "is_valid_mri": False,
            "person_detected": False,
            "reason": "Corrupted or unreadable image file.",
        }

    h, w = img.shape[:2]
    if h < 64 or w < 64:
        return {
            "status": "low_quality",
            "is_valid_mri": False,
            "person_detected": False,
            "reason": f"Image resolution ({w}x{h}) is too low.",
        }

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # STEP 2 & 3: Person Detection FIRST
    if _detect_person(img, gray):
        return {
            "status": "person_detected",
            "is_valid_mri": False,
            "person_detected": True,
            "reason": "Human face or person detected in the image.",
        }

    # STEP 4 & 5: Non-MRI check (color saturation + MobileNetV2)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if float(np.mean(hsv[:, :, 1])) > 25.0:
        return {
            "status": "invalid",
            "is_valid_mri": False,
            "person_detected": False,
            "reason": "Natural color photograph detected (not a Brain MRI scan).",
        }

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224))
    batch = preprocess_input(np.expand_dims(resized.astype(np.float32), axis=0))
    preds = _get_validator_model().predict(batch, verbose=0)
    top_pred = decode_predictions(preds, top=1)[0][0]

    # Check if image has a dark medical MRI border (corners are dark)
    corner_size = max(8, min(h, w) // 10)
    corners = [
        gray[:corner_size, :corner_size],
        gray[:corner_size, -corner_size:],
        gray[-corner_size:, :corner_size],
        gray[-corner_size:, -corner_size:],
    ]
    has_dark_mri_border = float(np.mean([np.mean(c) for c in corners])) < 35.0

    if float(top_pred[2]) >= 0.65 and not has_dark_mri_border:
        return {
            "status": "invalid",
            "is_valid_mri": False,
            "person_detected": False,
            "reason": f"Detected non-MRI content ('{top_pred[1]}', score {float(top_pred[2]):.2f}).",
        }

    # STEP 6: Image quality check
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 15.0:
        return {
            "status": "low_quality",
            "is_valid_mri": False,
            "person_detected": False,
            "reason": "Image quality insufficient (too blurry); upload another scan.",
        }

    return {
        "status": "valid",
        "is_valid_mri": True,
        "person_detected": False,
        "reason": "Valid Brain MRI scan.",
    }
