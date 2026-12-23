"""
Structured radiologist review summary generator.

Generates a concise, objective review summary strictly from actual model
outputs and verified image metadata. Never invents clinical findings or
claims a medical diagnosis.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List


def generate_review_summary(scan_record: Dict[str, Any]) -> Dict[str, Any]:
    """Build a structured review summary dictionary and copy-ready report text."""
    scan_id = scan_record.get("scan_id", "UNKNOWN")
    metadata = scan_record.get("metadata") or {}
    analysis = scan_record.get("analysis") or {}
    analysis_status = analysis.get("analysis_status") or "not_analyzed"

    status_labels = {
        "completed": "Analysis Completed (Research Aid Only)",
        "awaiting_model": "Pending ML Model Integration",
        "awaiting_config": "Pending Model Configuration",
        "error": "Analysis Error — Manual Review Required",
        "not_analyzed": "Uploaded — Not Yet Analyzed",
    }
    readable_status = status_labels.get(analysis_status, analysis_status)

    observations: List[str] = []
    if metadata:
        dims = metadata.get("dimensions", "unknown")
        fmt = metadata.get("format", "unknown")
        mode = metadata.get("mode", "unknown")
        size_kb = metadata.get("file_size_kb")
        stats = metadata.get("intensity_stats") or {}

        observations.append(
            f"Input image validated: {fmt} format, {dims}, color mode {mode}"
            + (f", file size {size_kb:.2f} KB." if isinstance(size_kb, (int, float)) else ".")
        )
        if stats:
            observations.append(
                f"Pixel intensity summary (0–255 scale): mean {stats.get('mean')}, "
                f"std {stats.get('std')}, min {stats.get('min')}, max {stats.get('max')}."
            )
        if metadata.get("is_grayscale_content") is False:
            observations.append(
                "Note: Uploaded image contains non-identical RGB channels; confirm it is an MRI slice."
            )

    if analysis_status == "completed":
        pred_label = analysis.get("predicted_label")
        score = analysis.get("model_score")
        score_type = analysis.get("score_type")
        model_used = analysis.get("model_used") or "configured model"
        observations.append(f"Model ({model_used}) output class: '{pred_label}'.")
        if score is not None:
            if score_type == "calibrated_probability":
                observations.append(
                    f"Reported calibrated probability score: {score:.4f} ({score * 100:.2f}%)."
                )
            else:
                observations.append(
                    f"Reported uncalibrated model score: {score:.4f} (do not interpret as clinical probability)."
                )
        flag_reason = analysis.get("flag_reason")
        if flag_reason:
            observations.append(flag_reason)
    elif analysis_status in ("awaiting_model", "awaiting_config"):
        observations.append(
            "No trained ML model output was generated because model integration is not yet complete."
        )
        missing = analysis.get("missing_requirements") or []
        if missing:
            observations.append(f"Pending integration item(s): {'; '.join(missing)}.")
    elif analysis_status == "error":
        observations.append(
            f"Model execution encountered an error: {analysis.get('message', 'Unknown error')}."
        )
    else:
        observations.append("Image has been uploaded and validated; analysis has not been triggered yet.")

    # Flagged slice accounting (strictly factual)
    is_flagged = analysis.get("is_flagged")
    if is_flagged is True:
        flagged_slices_text = f"1 slice flagged ({scan_id}) — requires radiologist verification."
        flagged_slice_ids = [scan_id]
    elif is_flagged is False:
        flagged_slices_text = "0 slices flagged by configured model rule."
        flagged_slice_ids = []
    elif analysis_status == "completed":
        flagged_slices_text = "Not determined — no flagging rule configured in model_config.json."
        flagged_slice_ids = []
    else:
        flagged_slices_text = "Not evaluated — trained model not yet integrated or run."
        flagged_slice_ids = []

    limitations: List[str] = [
        "Research and educational prototype for the Mars Shot X AI Hackathon only.",
        "Does not diagnose diseases, rule out pathology, or replace a qualified radiologist.",
        "Evaluates an individual 2D image slice without full 3D MRI volume, clinical history, or DICOM series metadata.",
    ]
    if analysis_status == "completed" and analysis.get("score_calibrated") is False:
        limitations.append(
            "Model score is uncalibrated and must not be interpreted as a diagnostic likelihood."
        )
    if analysis_status in ("awaiting_model", "awaiting_config"):
        limitations.append(
            "AI predictions, confidence scores, and automated slice flags are intentionally withheld until a validated model is integrated."
        )

    radiologist_review_text = (
        "YES — Mandatory qualified radiologist review is required before any clinical interpretation or decision."
    )

    generated_at = datetime.now(timezone.utc).isoformat()

    formatted_lines = [
        "BRAIN MRI REVIEW ASSISTANT — STRUCTURED SUMMARY",
        "=" * 50,
        f"Scan ID: {scan_id}",
        f"Generated At (UTC): {generated_at}",
        f"Analysis Status: {readable_status}",
        f"Flagged Slices: {flagged_slices_text}",
        "",
        "Model Observations:",
        *[f"  • {obs}" for obs in observations],
        "",
        "Limitations:",
        *[f"  • {lim}" for lim in limitations],
        "",
        f"Radiologist Review Required: {radiologist_review_text}",
    ]

    return {
        "scan_id": scan_id,
        "generated_at": generated_at,
        "analysis_status": readable_status,
        "analysis_status_code": analysis_status,
        "flagged_slices": flagged_slices_text,
        "flagged_slice_ids": flagged_slice_ids,
        "model_observations": observations,
        "limitations": limitations,
        "radiologist_review_required": True,
        "radiologist_review_statement": radiologist_review_text,
        "formatted_text": "\n".join(formatted_lines),
    }
