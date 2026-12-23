"""
Lightweight JSON persistence for scan history, dashboard metrics, and
ML-developer-supplied evaluation results.

No fake scans, no fake dashboard statistics, and no invented evaluation metrics.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCANS_FILE = DATA_DIR / "scans.json"
PREVIEWS_DIR = BASE_DIR / "assets" / "previews"
EVALUATION_FILE = BASE_DIR / "models" / "evaluation_results.json"

_LOCK = threading.Lock()


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "models").mkdir(parents=True, exist_ok=True)


def _read_scans_unlocked() -> List[Dict[str, Any]]:
    ensure_dirs()
    if not SCANS_FILE.exists():
        return []
    try:
        data = json.loads(SCANS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _write_scans_unlocked(scans: List[Dict[str, Any]]) -> None:
    ensure_dirs()
    tmp_path = SCANS_FILE.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(scans, indent=2), encoding="utf-8")
    tmp_path.replace(SCANS_FILE)


def list_scans() -> List[Dict[str, Any]]:
    with _LOCK:
        scans = _read_scans_unlocked()
    return sorted(scans, key=lambda s: s.get("uploaded_at", ""), reverse=True)


def get_scan(scan_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        scans = _read_scans_unlocked()
    for scan in scans:
        if scan.get("scan_id") == scan_id:
            return scan
    return None


def save_scan(scan_record: Dict[str, Any]) -> Dict[str, Any]:
    with _LOCK:
        scans = _read_scans_unlocked()
        scan_id = scan_record.get("scan_id")
        replaced = False
        for idx, existing in enumerate(scans):
            if existing.get("scan_id") == scan_id:
                scans[idx] = scan_record
                replaced = True
                break
        if not replaced:
            scans.append(scan_record)
        _write_scans_unlocked(scans)
    return scan_record


def delete_scan(scan_id: str) -> bool:
    with _LOCK:
        scans = _read_scans_unlocked()
        remaining = [s for s in scans if s.get("scan_id") != scan_id]
        if len(remaining) == len(scans):
            return False
        _write_scans_unlocked(remaining)

    preview_path = PREVIEWS_DIR / f"{scan_id}.png"
    if preview_path.exists():
        preview_path.unlink(missing_ok=True)
    return True


def save_preview_bytes(scan_id: str, png_bytes: bytes) -> Path:
    ensure_dirs()
    path = PREVIEWS_DIR / f"{scan_id}.png"
    path.write_bytes(png_bytes)
    return path


def get_preview_path(scan_id: str) -> Optional[Path]:
    path = PREVIEWS_DIR / f"{scan_id}.png"
    return path if path.exists() else None


def get_dashboard_stats() -> Dict[str, Any]:
    scans = list_scans()
    total_scans = len(scans)
    analyzed_scans = sum(
        1 for s in scans if (s.get("analysis") or {}).get("analysis_status") == "completed"
    )
    flagged_slices = sum(
        1 for s in scans if (s.get("analysis") or {}).get("is_flagged") is True
    )
    awaiting_model_scans = sum(
        1
        for s in scans
        if (s.get("analysis") or {}).get("analysis_status") in ("awaiting_model", "awaiting_config")
    )
    reviewed_by_radiologist = sum(
        1 for s in scans if s.get("radiologist_status") == "reviewed"
    )
    return {
        "total_scans": total_scans,
        "analyzed_scans": analyzed_scans,
        "flagged_slices": flagged_slices,
        "awaiting_model_scans": awaiting_model_scans,
        "reviewed_by_radiologist": reviewed_by_radiologist,
        "recent_scans": [
            {
                "scan_id": s.get("scan_id"),
                "filename": (s.get("metadata") or {}).get("filename"),
                "dimensions": (s.get("metadata") or {}).get("dimensions"),
                "format": (s.get("metadata") or {}).get("format"),
                "uploaded_at": s.get("uploaded_at"),
                "analysis_status": (s.get("analysis") or {}).get("analysis_status", "not_analyzed"),
                "predicted_label": (s.get("analysis") or {}).get("predicted_label"),
                "is_flagged": (s.get("analysis") or {}).get("is_flagged"),
                "slice_review_status": (s.get("analysis") or {}).get("slice_review_status", "Uploaded"),
                "radiologist_status": s.get("radiologist_status", "pending_review"),
                "preview_url": s.get("preview_url"),
            }
            for s in scans[:8]
        ],
    }


def get_evaluation_results() -> Dict[str, Any]:
    """
    Load genuine evaluation results supplied by the ML developer at
    ``models/evaluation_results.json``. Never invents metrics.
    """
    if not EVALUATION_FILE.exists():
        return {
            "available": False,
            "message": (
                "No evaluation results file found yet. Place the ML developer's validated "
                "metrics at backend/models/evaluation_results.json to populate this dashboard."
            ),
            "expected_path": str(EVALUATION_FILE),
            "metrics": None,
            "confusion_matrix": None,
            "class_labels": None,
            "per_class_metrics": None,
            "metadata": None,
        }

    try:
        raw = json.loads(EVALUATION_FILE.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("evaluation_results.json must be a JSON object.")

        metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
        return {
            "available": True,
            "message": "Loaded evaluation results provided by the ML developer.",
            "expected_path": str(EVALUATION_FILE),
            "metrics": {
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1_score": metrics.get("f1_score"),
            },
            "confusion_matrix": raw.get("confusion_matrix"),
            "class_labels": raw.get("class_labels"),
            "per_class_metrics": raw.get("per_class_metrics"),
            "metadata": {
                "model_name": raw.get("model_name"),
                "model_version": raw.get("model_version"),
                "dataset_name": raw.get("dataset_name"),
                "sample_count": raw.get("sample_count"),
                "averaging_method": raw.get("averaging_method"),
                "evaluated_at": raw.get("evaluated_at"),
                "notes": raw.get("notes"),
            },
        }
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return {
            "available": False,
            "message": f"Failed to load evaluation_results.json: {exc}",
            "expected_path": str(EVALUATION_FILE),
            "metrics": None,
            "confusion_matrix": None,
            "class_labels": None,
            "per_class_metrics": None,
            "metadata": None,
        }
