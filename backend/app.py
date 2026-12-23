"""
FastAPI backend for the Brain MRI Review Assistant (Mars Shot X AI Hackathon).

Run locally:
    uvicorn app:app --reload --port 8000
or:
    python app.py

Research and radiologist assistance prototype only — not for clinical diagnosis.
"""

from __future__ import annotations

import io
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from predict import get_model_status, predict_image
from src.preprocessing import ImageValidationError, validate_and_inspect_image
from storage import (
    delete_scan,
    ensure_dirs,
    get_dashboard_stats,
    get_evaluation_results,
    get_preview_path,
    get_scan,
    list_scans,
    save_preview_bytes,
    save_scan,
)
from summary import generate_review_summary

ensure_dirs()

app = FastAPI(
    title="Brain MRI Review Assistant API",
    description=(
        "Python FastAPI backend for research-only brain MRI review assistance. "
        "Separates image validation/preprocessing, ML model integration (predict.py), "
        "and structured review summary generation (summary.py)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200",
        "http://127.0.0.1:4200",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RadiologistReviewUpdate(BaseModel):
    radiologist_status: str = Field(
        ...,
        pattern="^(pending_review|reviewed|needs_followup)$",
        description="Manual radiologist review status.",
    )
    radiologist_notes: Optional[str] = Field(
        default="",
        max_length=2000,
        description="Optional radiologist observation notes.",
    )


def _generate_scan_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"MRI-{timestamp}-{suffix}"


def _build_initial_scan_record(
    scan_id: str,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    record: Dict[str, Any] = {
        "scan_id": scan_id,
        "uploaded_at": now,
        "preview_url": f"/api/scans/{scan_id}/preview",
        "metadata": metadata,
        "analysis": {
            "analysis_status": "not_analyzed",
            "model_used": None,
            "model_version": None,
            "framework": None,
            "analyzed_at": None,
            "predicted_label": None,
            "model_score": None,
            "score_type": None,
            "score_calibrated": None,
            "class_scores": None,
            "slice_review_status": "Uploaded — Ready for Analysis",
            "is_flagged": None,
            "flag_reason": None,
            "requires_radiologist_review": True,
            "message": "Image validated and ready. Click 'Analyze MRI' to run model inference.",
            "missing_requirements": [],
        },
        "radiologist_status": "pending_review",
        "radiologist_notes": "",
    }
    record["summary"] = generate_review_summary(record)
    return record


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "Brain MRI Review Assistant API",
        "disclaimer": "Research and radiologist assistance only. Not a diagnostic device.",
        "model_status": get_model_status(),
    }


@app.get("/api/dashboard")
def dashboard() -> Dict[str, Any]:
    return {
        "stats": get_dashboard_stats(),
        "model_status": get_model_status(),
        "evaluation_available": get_evaluation_results().get("available", False),
    }


@app.get("/api/model/status")
def model_status() -> Dict[str, Any]:
    return get_model_status()


@app.get("/api/integration/templates")
def integration_templates() -> Dict[str, Any]:
    return {
        "model_config_template": {
            "model_name": "<ML_MODEL_NAME>",
            "model_version": "<VERSION_TAG>",
            "framework": "<tensorflow | keras | pytorch | onnx>",
            "model_file": "trained_model.keras",
            "class_labels": ["<CLASS_0>", "<CLASS_1>"],
            "flagging_classes": ["<CLASS_REQUIRING_REVIEW>"],
            "flag_threshold": 0.5,
            "apply_softmax": False,
            "score_calibrated": False,
            "preprocessing": {
                "input_size": [224, 224],
                "color_mode": "rgb",
                "normalization": "0_1",
                "channel_order": "HWC",
                "add_batch_dim": True,
                "dtype": "float32",
            },
        },
        "evaluation_results_template": {
            "model_name": "<ML_MODEL_NAME>",
            "model_version": "<VERSION_TAG>",
            "dataset_name": "<VALIDATION_OR_TEST_SET_NAME>",
            "sample_count": 0,
            "averaging_method": "macro",
            "evaluated_at": "<ISO_8601_TIMESTAMP>",
            "class_labels": ["<CLASS_0>", "<CLASS_1>"],
            "metrics": {
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
            },
            "confusion_matrix": [[0, 0], [0, 0]],
            "per_class_metrics": [],
            "notes": "<NOTES_ON_VALIDATION_PROTOCOL_AND_CALIBRATION>",
        },
    }


@app.post("/api/scans/upload")
async def upload_mri(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename on uploaded file.")

    image_bytes = await file.read()
    try:
        metadata, sanitized_png = validate_and_inspect_image(image_bytes, file.filename)
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    scan_id = _generate_scan_id()
    save_preview_bytes(scan_id, sanitized_png)
    record = _build_initial_scan_record(scan_id, metadata)
    save_scan(record)
    return record


@app.post("/api/scans/{scan_id}/analyze")
def analyze_mri(scan_id: str) -> Dict[str, Any]:
    record = get_scan(scan_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found.")

    preview_path = get_preview_path(scan_id)
    if preview_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Image file for scan '{scan_id}' is missing from storage.",
        )

    image_bytes = preview_path.read_bytes()
    metadata = record.get("metadata") or {}
    analysis = predict_image(
        image_bytes=image_bytes,
        filename=metadata.get("filename", f"{scan_id}.png"),
        metadata=metadata,
    )
    record["analysis"] = analysis
    record["summary"] = generate_review_summary(record)
    save_scan(record)
    return record


@app.post("/api/scans/upload-and-analyze")
async def upload_and_analyze_mri(file: UploadFile = File(...)) -> Dict[str, Any]:
    uploaded = await upload_mri(file)
    return analyze_mri(uploaded["scan_id"])


@app.get("/api/scans")
def get_all_scans() -> Dict[str, Any]:
    scans = list_scans()
    return {"count": len(scans), "scans": scans}


@app.get("/api/scans/export.csv")
def export_scans_csv() -> StreamingResponse:
    import pandas as pd

    scans = list_scans()
    rows = []
    for s in scans:
        meta = s.get("metadata") or {}
        analysis = s.get("analysis") or {}
        rows.append(
            {
                "scan_id": s.get("scan_id"),
                "filename": meta.get("filename"),
                "format": meta.get("format"),
                "dimensions": meta.get("dimensions"),
                "file_size_kb": meta.get("file_size_kb"),
                "uploaded_at": s.get("uploaded_at"),
                "analysis_status": analysis.get("analysis_status"),
                "predicted_label": analysis.get("predicted_label"),
                "model_score": analysis.get("model_score"),
                "score_type": analysis.get("score_type"),
                "is_flagged": analysis.get("is_flagged"),
                "slice_review_status": analysis.get("slice_review_status"),
                "radiologist_status": s.get("radiologist_status"),
                "radiologist_notes": s.get("radiologist_notes"),
            }
        )
    df = pd.DataFrame(rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="mri_scan_history.csv"'},
    )


@app.get("/api/scans/{scan_id}")
def get_single_scan(scan_id: str) -> Dict[str, Any]:
    record = get_scan(scan_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found.")
    return record


@app.patch("/api/scans/{scan_id}/review")
def update_radiologist_review(
    scan_id: str,
    payload: RadiologistReviewUpdate,
) -> Dict[str, Any]:
    record = get_scan(scan_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found.")

    record["radiologist_status"] = payload.radiologist_status
    record["radiologist_notes"] = (payload.radiologist_notes or "").strip()
    record["reviewed_at"] = datetime.now(timezone.utc).isoformat()
    save_scan(record)
    return record


@app.delete("/api/scans/{scan_id}")
def remove_scan(scan_id: str) -> Dict[str, Any]:
    deleted = delete_scan(scan_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found.")
    return {"deleted": True, "scan_id": scan_id}


@app.get("/api/scans/{scan_id}/preview")
def get_scan_preview(scan_id: str) -> FileResponse:
    preview_path = get_preview_path(scan_id)
    if preview_path is None:
        raise HTTPException(status_code=404, detail="Preview image not found.")
    return FileResponse(preview_path, media_type="image/png")


@app.get("/api/evaluation")
def evaluation() -> Dict[str, Any]:
    return get_evaluation_results()


@app.get("/api/evaluation/confusion-matrix.png")
def evaluation_confusion_matrix_png() -> Response:
    eval_data = get_evaluation_results()
    if not eval_data.get("available"):
        raise HTTPException(
            status_code=404,
            detail="No real evaluation results available to render a confusion matrix.",
        )
    matrix = eval_data.get("confusion_matrix")
    labels = eval_data.get("class_labels")
    if not matrix or not labels:
        raise HTTPException(
            status_code=404,
            detail="evaluation_results.json is missing confusion_matrix or class_labels.",
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    im = ax.imshow(cm, cmap="Blues", aspect="auto")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, color="#0B1F3A", fontsize=9, rotation=20, ha="right")
    ax.set_yticklabels(labels, color="#0B1F3A", fontsize=9)
    ax.set_xlabel("Predicted Label", color="#0B1F3A", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Label", color="#0B1F3A", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_title("Confusion Matrix (ML Evaluation)", color="#0B1F3A", fontsize=11, fontweight="bold", pad=12)

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j]) if cm[i, j].is_integer() else round(float(cm[i, j]), 2)
            text_color = "#FFFFFF" if cm[i, j] > threshold else "#0B1F3A"
            ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=11, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return Response(content=buf.getvalue(), media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
