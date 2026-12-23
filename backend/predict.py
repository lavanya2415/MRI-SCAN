"""
Model integration and inference module for Brain MRI Review Assistant.

STRICT INTEGRITY GUARANTEES:
- Never produces fake AI predictions.
- Never generates random confidence scores.
- Never assumes class labels or preprocessing parameters.
- Gracefully reports missing model artifacts or configuration so the ML
  developer can plug in the trained model cleanly.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.preprocessing import PreprocessingConfigError, preprocess_for_model

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CONFIG_PATH = MODELS_DIR / "model_config.json"
CUSTOM_PREDICT_PATH = MODELS_DIR / "custom_predict.py"

CANDIDATE_MODEL_NAMES = [
    "trained_model",
    "trained_model.keras",
    "trained_model.h5",
    "trained_model.pt",
    "trained_model.pth",
    "trained_model.onnx",
    "model.keras",
    "model.h5",
    "model.pt",
    "model.pth",
    "model.onnx",
]

# In-memory cache so the trained model loads once per config/file mtime
_MODEL_CACHE: Dict[str, Any] = {
    "key": None,
    "model": None,
    "framework": None,
    "custom_fn": None,
}


def _read_config() -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not CONFIG_PATH.exists():
        return None, None
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, "models/model_config.json must contain a JSON object."
        return data, None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Failed to parse models/model_config.json: {exc}"


def _locate_model_file(config: Optional[Dict[str, Any]]) -> Optional[Path]:
    if not MODELS_DIR.exists():
        return None

    if config and isinstance(config.get("model_file"), str) and config["model_file"].strip():
        candidate = MODELS_DIR / config["model_file"].strip()
        if candidate.exists():
            return candidate

    for name in CANDIDATE_MODEL_NAMES:
        candidate = MODELS_DIR / name
        if candidate.exists():
            return candidate
    return None


def _is_preprocessing_configured(config: Optional[Dict[str, Any]]) -> bool:
    if not config:
        return False
    prep = config.get("preprocessing")
    if not isinstance(prep, dict):
        return False
    required = ("input_size", "color_mode", "normalization")
    return all(prep.get(k) not in (None, "") for k in required)


def _has_valid_class_labels(config: Optional[Dict[str, Any]]) -> bool:
    if not config:
        return False
    labels = config.get("class_labels")
    return isinstance(labels, list) and len(labels) > 0 and all(
        isinstance(lbl, str) and lbl.strip() for lbl in labels
    )


def get_model_status() -> Dict[str, Any]:
    """Inspect the ``models/`` directory and report real integration readiness."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config, config_error = _read_config()
    model_path = _locate_model_file(config)
    custom_hook_found = CUSTOM_PREDICT_PATH.exists()

    missing: List[str] = []
    if not model_path and not custom_hook_found:
        missing.append("Trained model file in models/ (e.g., trained_model.keras, .h5, .pt, .pth, .onnx)")
    if config_error:
        missing.append(config_error)
    elif config is None:
        missing.append("Class labels and preprocessing spec in models/model_config.json")
    else:
        if not _has_valid_class_labels(config):
            missing.append("Valid 'class_labels' list in models/model_config.json")
        if not _is_preprocessing_configured(config) and not custom_hook_found:
            missing.append("Valid 'preprocessing' block (input_size, color_mode, normalization) in models/model_config.json")

    framework = None
    if config and isinstance(config.get("framework"), str):
        framework = config["framework"].strip().lower()
    elif model_path:
        suffix = model_path.suffix.lower()
        if suffix in (".pt", ".pth"):
            framework = "pytorch"
        elif suffix in (".h5", ".keras"):
            framework = "tensorflow"
        elif suffix == ".onnx":
            framework = "onnx"

    if missing:
        if not model_path and not custom_hook_found:
            status_code = "awaiting_model"
            message = (
                "No trained ML model is installed yet. Upload & metadata validation work now, "
                "and AI inference will activate automatically once the ML developer provides "
                "the model file and model_config.json."
            )
        else:
            status_code = "awaiting_config"
            message = (
                "A model artifact was detected, but required configuration is incomplete. "
                "Please supply the missing items listed below before running AI inference."
            )
        return {
            "model_loaded": False,
            "status_code": status_code,
            "message": message,
            "models_directory": str(MODELS_DIR),
            "model_file_found": model_path.name if model_path else None,
            "config_found": config is not None,
            "custom_predict_found": custom_hook_found,
            "framework": framework,
            "model_name": config.get("model_name") if config else None,
            "model_version": config.get("model_version") if config else None,
            "class_labels": config.get("class_labels") if config and _has_valid_class_labels(config) else None,
            "preprocessing_configured": _is_preprocessing_configured(config),
            "score_calibrated": config.get("score_calibrated") if config and isinstance(config.get("score_calibrated"), bool) else None,
            "flagging_configured": bool(config and (config.get("flagging_classes") or config.get("flag_threshold") is not None)),
            "missing_requirements": missing,
        }

    return {
        "model_loaded": True,
        "status_code": "ready",
        "message": "Trained model and configuration detected. Ready for inference.",
        "models_directory": str(MODELS_DIR),
        "model_file_found": model_path.name if model_path else None,
        "config_found": True,
        "custom_predict_found": custom_hook_found,
        "framework": framework or "custom",
        "model_name": config.get("model_name") if config else None,
        "model_version": config.get("model_version") if config else None,
        "class_labels": config.get("class_labels") if config else None,
        "preprocessing_configured": _is_preprocessing_configured(config),
        "score_calibrated": bool(config.get("score_calibrated", False)) if config else False,
        "flagging_configured": bool(config and (config.get("flagging_classes") or config.get("flag_threshold") is not None)),
        "missing_requirements": [],
    }


def _load_custom_predict_fn() -> Callable[..., Dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("custom_predict", CUSTOM_PREDICT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load models/custom_predict.py.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "predict", None)
    if not callable(fn):
        raise RuntimeError("models/custom_predict.py must define a callable 'predict(...)' function.")
    return fn


def _load_model_artifact(model_path: Path, framework: str) -> Any:
    if framework in ("tensorflow", "keras"):
        import tensorflow as tf  # type: ignore

        return tf.keras.models.load_model(str(model_path))

    if framework in ("pytorch", "torch"):
        import torch  # type: ignore

        device = torch.device("cpu")
        loaded = torch.load(str(model_path), map_location=device, weights_only=False)
        if hasattr(loaded, "eval"):
            loaded.eval()
            return loaded
        raise RuntimeError(
            "Loaded PyTorch file is a state_dict rather than a full model. "
            "Provide a TorchScript/full model or implement models/custom_predict.py."
        )

    if framework == "onnx":
        import onnxruntime as ort  # type: ignore

        return ort.InferenceSession(str(model_path))

    raise RuntimeError(
        f"Unsupported framework '{framework}'. Supported: 'tensorflow', 'keras', 'pytorch', 'onnx', "
        "or supply models/custom_predict.py."
    )


def _ensure_loaded(model_path: Optional[Path], framework: str, use_custom: bool) -> Tuple[Any, Optional[Callable[..., Dict[str, Any]]]]:
    mtime_parts = [
        str(model_path.stat().st_mtime) if model_path and model_path.exists() else "none",
        str(CONFIG_PATH.stat().st_mtime) if CONFIG_PATH.exists() else "none",
        str(CUSTOM_PREDICT_PATH.stat().st_mtime) if use_custom else "none",
    ]
    cache_key = f"{framework}|{'|'.join(mtime_parts)}"

    if _MODEL_CACHE["key"] == cache_key:
        return _MODEL_CACHE["model"], _MODEL_CACHE["custom_fn"]

    custom_fn = _load_custom_predict_fn() if use_custom else None
    model = _load_model_artifact(model_path, framework) if (model_path and not use_custom) else None

    _MODEL_CACHE["key"] = cache_key
    _MODEL_CACHE["model"] = model
    _MODEL_CACHE["framework"] = framework
    _MODEL_CACHE["custom_fn"] = custom_fn
    return model, custom_fn


def _normalize_raw_scores(raw_output: np.ndarray, class_labels: List[str], config: Dict[str, Any]) -> np.ndarray:
    arr = np.asarray(raw_output, dtype=np.float64).squeeze()
    if arr.ndim == 0:
        arr = np.array([float(arr)], dtype=np.float64)

    # Single sigmoid output for binary classification
    if arr.size == 1 and len(class_labels) == 2:
        p = float(arr.item())
        if not (0.0 <= p <= 1.0):
            p = float(1.0 / (1.0 + np.exp(-p)))
        return np.array([1.0 - p, p], dtype=np.float64)

    if arr.size != len(class_labels):
        raise RuntimeError(
            f"Model output size ({arr.size}) does not match number of class_labels ({len(class_labels)})."
        )

    apply_softmax = bool(config.get("apply_softmax", False))
    if apply_softmax:
        shifted = arr - np.max(arr)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals)
    return arr


def _evaluate_flagging(
    predicted_label: str,
    top_score: Optional[float],
    config: Dict[str, Any],
) -> Tuple[Optional[bool], str]:
    flagging_classes = config.get("flagging_classes")
    flag_threshold = config.get("flag_threshold")

    if not flagging_classes and flag_threshold is None:
        return (
            None,
            "Flagging rules are not defined in model_config.json (set 'flagging_classes' "
            "and/or 'flag_threshold'). Manual radiologist review is required.",
        )

    normalized_flags = {str(c).strip().lower() for c in (flagging_classes or [])}
    in_flag_class = predicted_label.strip().lower() in normalized_flags if normalized_flags else True

    if flag_threshold is not None and top_score is not None:
        meets_threshold = float(top_score) >= float(flag_threshold)
        if in_flag_class and meets_threshold:
            return (
                True,
                f"Model output '{predicted_label}' matched flagging criteria "
                f"(score {top_score:.4f} ≥ threshold {float(flag_threshold):.2f}). "
                "Flagged for radiologist review.",
            )
        return (
            False,
            f"Model output '{predicted_label}' did not trigger the configured flagging rule. "
            "Standard radiologist review still applies.",
        )

    if in_flag_class:
        return (
            True,
            f"Model output '{predicted_label}' is listed in flagging_classes. "
            "Flagged for radiologist review.",
        )
    return (
        False,
        f"Model output '{predicted_label}' is not in flagging_classes. "
        "Standard radiologist review still applies.",
    )


def predict_image(
    image_bytes: bytes,
    filename: str,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run genuine inference on an uploaded MRI image if a trained model and
    its configuration are installed; otherwise return an honest
    ``awaiting_model`` placeholder result with zero fabricated values.
    """
    analyzed_at = datetime.now(timezone.utc).isoformat()
    status = get_model_status()

    if not status["model_loaded"]:
        return {
            "analysis_status": status["status_code"],
            "model_used": None,
            "model_version": None,
            "framework": status["framework"],
            "analyzed_at": analyzed_at,
            "predicted_label": None,
            "model_score": None,
            "score_type": None,
            "score_calibrated": None,
            "class_scores": None,
            "slice_review_status": "Awaiting Model Integration",
            "is_flagged": None,
            "flag_reason": (
                "Slice flagging requires a trained model and class mapping from the ML developer. "
                "No automated prediction or score was generated."
            ),
            "requires_radiologist_review": True,
            "message": status["message"],
            "missing_requirements": status["missing_requirements"],
        }

    config, _ = _read_config()
    assert config is not None
    class_labels: List[str] = list(config["class_labels"])
    score_calibrated = bool(config.get("score_calibrated", False))
    score_type = "calibrated_probability" if score_calibrated else "uncalibrated_model_score"
    framework = status["framework"] or "custom"
    model_path = _locate_model_file(config)
    use_custom = bool(status["custom_predict_found"])

    try:
        model, custom_fn = _ensure_loaded(model_path, framework, use_custom)

        if custom_fn is not None:
            raw_result = custom_fn(
                image_bytes=image_bytes,
                filename=filename,
                metadata=metadata,
                config=config,
            )
            predicted_label = str(raw_result["predicted_label"])
            raw_score = raw_result.get("model_score")
            top_score = float(raw_score) if raw_score is not None else None
            class_scores = raw_result.get("class_scores")
        else:
            tensor = preprocess_for_model(image_bytes, config.get("preprocessing", {}))
            if framework in ("tensorflow", "keras"):
                raw_out = model.predict(tensor, verbose=0)
            elif framework in ("pytorch", "torch"):
                import torch  # type: ignore

                with torch.no_grad():
                    inp = torch.from_numpy(tensor)
                    out = model(inp)
                    raw_out = out.detach().cpu().numpy()
            elif framework == "onnx":
                input_name = model.get_inputs()[0].name
                raw_out = model.run(None, {input_name: tensor})[0]
            else:
                raise RuntimeError(f"Unsupported framework '{framework}'.")

            scores = _normalize_raw_scores(np.asarray(raw_out), class_labels, config)
            top_idx = int(np.argmax(scores))
            predicted_label = class_labels[top_idx]
            top_score = round(float(scores[top_idx]), 6)
            class_scores = [
                {"label": label, "score": round(float(score), 6)}
                for label, score in zip(class_labels, scores)
            ]

        is_flagged, flag_reason = _evaluate_flagging(predicted_label, top_score, config)
        slice_review_status = (
            "Flagged for Radiologist Review"
            if is_flagged is True
            else "No Flag Triggered (Review Required)"
            if is_flagged is False
            else "Model Output Ready (Unflagged Rule)"
        )

        return {
            "analysis_status": "completed",
            "model_used": config.get("model_name") or (model_path.name if model_path else "custom_predict"),
            "model_version": config.get("model_version"),
            "framework": framework,
            "analyzed_at": analyzed_at,
            "predicted_label": predicted_label,
            "model_score": top_score,
            "score_type": score_type if top_score is not None else None,
            "score_calibrated": score_calibrated if top_score is not None else None,
            "class_scores": class_scores,
            "slice_review_status": slice_review_status,
            "is_flagged": is_flagged,
            "flag_reason": flag_reason,
            "requires_radiologist_review": True,
            "message": (
                "Inference completed using the configured ML model. "
                "This output is for research and radiologist assistance only — not a medical diagnosis."
            ),
            "missing_requirements": [],
        }

    except PreprocessingConfigError as exc:
        return {
            "analysis_status": "error",
            "model_used": model_path.name if model_path else None,
            "model_version": config.get("model_version"),
            "framework": framework,
            "analyzed_at": analyzed_at,
            "predicted_label": None,
            "model_score": None,
            "score_type": None,
            "score_calibrated": None,
            "class_scores": None,
            "slice_review_status": "Preprocessing Configuration Error",
            "is_flagged": None,
            "flag_reason": str(exc),
            "requires_radiologist_review": True,
            "message": f"Preprocessing failed: {exc}",
            "missing_requirements": [str(exc)],
        }
    except Exception as exc:  # pragma: no cover - runtime ML deps vary
        return {
            "analysis_status": "error",
            "model_used": model_path.name if model_path else None,
            "model_version": config.get("model_version"),
            "framework": framework,
            "analyzed_at": analyzed_at,
            "predicted_label": None,
            "model_score": None,
            "score_type": None,
            "score_calibrated": None,
            "class_scores": None,
            "slice_review_status": "Model Execution Error",
            "is_flagged": None,
            "flag_reason": str(exc),
            "requires_radiologist_review": True,
            "message": f"Model inference could not complete: {exc}",
            "missing_requirements": [],
        }
