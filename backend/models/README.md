# Model Integration Directory (`backend/models/`)

Drop the ML developer's validated artifacts here to activate live AI inference and evaluation metrics automatically — **no frontend changes required**.

## Files to Provide

1. **Trained model file** — e.g. `trained_model.keras`, `trained_model.h5`, `trained_model.pt`, `trained_model.pth`, or `trained_model.onnx` (or configure `model_file` in `model_config.json`).
2. **`model_config.json`** — exact class labels, framework, preprocessing specs, score calibration flag, and flagging rules (copy and edit from `model_config.example.json`).
3. **`evaluation_results.json`** (optional, for the Evaluation Dashboard) — genuine test-set metrics and confusion matrix (copy and edit from `evaluation_results.example.json`).
4. **`custom_predict.py`** (optional) — if your model uses custom architecture/loading (e.g. a PyTorch `state_dict` or multi-stage preprocessing), define:

```python
def predict(image_bytes: bytes, filename: str, metadata: dict, config: dict) -> dict:
    return {
        "predicted_label": "<ACTUAL_CLASS_LABEL>",
        "model_score": 0.0,  # real model output or None
        "class_scores": [
            {"label": "<CLASS_0>", "score": 0.0},
            {"label": "<CLASS_1>", "score": 0.0},
        ],
    }
```

> **Do not rename `.example.json` files without replacing placeholders with real values.** The backend intentionally ignores `.example.json` files so fake metrics or assumed class labels are never displayed.
