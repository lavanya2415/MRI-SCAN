"""
Image validation, metadata extraction, and model preprocessing utilities
for the Brain MRI Review Assistant.

IMPORTANT:
- This module never invents preprocessing parameters for an unknown model.
- Model-specific preprocessing (target size, color mode, normalization,
  channel ordering) must be provided via ``models/model_config.json`` by
  the ML developer.
"""

from __future__ import annotations

import hashlib
import io
import math
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - optional at import time
    cv2 = None


ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_FORMATS = {"PNG", "JPEG", "MPO"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 8192


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or dimension checks."""


class PreprocessingConfigError(ValueError):
    """Raised when model preprocessing requirements are missing or invalid."""


def _extension(filename: str) -> str:
    lower = filename.lower().strip()
    if "." not in lower:
        return ""
    return "." + lower.rsplit(".", 1)[1]


def validate_and_inspect_image(
    image_bytes: bytes,
    filename: str,
) -> Tuple[Dict[str, Any], bytes]:
    """
    Validate an uploaded MRI image (PNG, JPG, JPEG), compute genuine
    image metadata using Pillow / NumPy / OpenCV (when installed), and
    return ``(metadata_dict, sanitized_png_bytes)``.
    """
    if not image_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        mb = MAX_FILE_SIZE_BYTES / (1024 * 1024)
        raise ImageValidationError(f"File exceeds the {mb:.0f} MB size limit.")

    ext = _extension(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            "Unsupported file extension. Please upload a PNG, JPG, or JPEG image."
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as img_check:
            img_format = (img_check.format or "").upper()
            img_check.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(
            "The uploaded file could not be decoded as a valid image."
        ) from exc

    if img_format not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f"Unsupported image format '{img_format or 'unknown'}'. Expected PNG or JPEG."
        )

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        width, height = img.size
        if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
            raise ImageValidationError(
                f"Image dimensions ({width}x{height}) are too small. "
                f"Minimum supported dimension is {MIN_IMAGE_DIM}px."
            )
        if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
            raise ImageValidationError(
                f"Image dimensions ({width}x{height}) exceed the maximum supported "
                f"dimension of {MAX_IMAGE_DIM}px."
            )

        mode = img.mode
        dpi_info = img.info.get("dpi")
        dpi = [round(float(dpi_info[0]), 2), round(float(dpi_info[1]), 2)] if (
            isinstance(dpi_info, tuple) and len(dpi_info) == 2
        ) else None

        # Convert to RGB or L cleanly for stats & safe PNG preview
        if mode in ("L", "I;16", "I", "F", "1"):
            preview_img = img.convert("L")
            channels = 1
            stats_arr = np.asarray(preview_img, dtype=np.float32)
            is_grayscale = True
        else:
            rgb_img = img.convert("RGB")
            preview_img = rgb_img
            channels = 3
            arr_rgb = np.asarray(rgb_img, dtype=np.float32)
            # Check whether all three channels are identical (grayscale stored as RGB)
            is_grayscale = bool(
                np.allclose(arr_rgb[..., 0], arr_rgb[..., 1], atol=1.0)
                and np.allclose(arr_rgb[..., 1], arr_rgb[..., 2], atol=1.0)
            )
            stats_arr = arr_rgb.mean(axis=2)

        preview_buf = io.BytesIO()
        preview_img.save(preview_buf, format="PNG")
        sanitized_png = preview_buf.getvalue()

    sha256_hash = hashlib.sha256(image_bytes).hexdigest()
    gcd = math.gcd(width, height)
    aspect_ratio = f"{width // gcd}:{height // gcd}" if gcd else f"{width}:{height}"

    # Compute genuine basic intensity statistics (strictly factual, non-diagnostic)
    intensity_stats: Dict[str, float] = {
        "min": round(float(np.min(stats_arr)), 2),
        "max": round(float(np.max(stats_arr)), 2),
        "mean": round(float(np.mean(stats_arr)), 2),
        "std": round(float(np.std(stats_arr)), 2),
        "median": round(float(np.median(stats_arr)), 2),
        "background_ratio_pct": round(float(np.mean(stats_arr <= 5.0) * 100.0), 2),
    }

    # Optional OpenCV Laplacian sharpness variance (strictly image-quality metric)
    quality_metrics: Dict[str, Any] = {}
    if cv2 is not None:
        gray_u8 = np.clip(stats_arr, 0, 255).astype(np.uint8)
        lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())
        quality_metrics["laplacian_variance"] = round(lap_var, 2)
        quality_metrics["opencv_available"] = True
    else:
        quality_metrics["opencv_available"] = False

    metadata: Dict[str, Any] = {
        "filename": filename,
        "format": "JPEG" if img_format == "MPO" else img_format,
        "extension": ext,
        "mode": mode,
        "width": width,
        "height": height,
        "dimensions": f"{width} × {height} px",
        "channels": channels,
        "is_grayscale_content": is_grayscale,
        "aspect_ratio": aspect_ratio,
        "file_size_bytes": len(image_bytes),
        "file_size_kb": round(len(image_bytes) / 1024.0, 2),
        "dpi": dpi,
        "sha256": sha256_hash,
        "intensity_stats": intensity_stats,
        "quality_metrics": quality_metrics,
        "validation_passed": True,
        "validation_checks": [
            {"check": "File extension", "status": "passed", "detail": ext.upper()},
            {"check": "Image integrity", "status": "passed", "detail": img_format},
            {
                "check": "Dimensions",
                "status": "passed",
                "detail": f"{width}×{height} px (within {MIN_IMAGE_DIM}–{MAX_IMAGE_DIM}px)",
            },
            {
                "check": "File size",
                "status": "passed",
                "detail": f"{len(image_bytes) / 1024.0:.1f} KB",
            },
        ],
    }

    return metadata, sanitized_png


def preprocess_for_model(
    image_bytes: bytes,
    preprocessing_config: Dict[str, Any],
) -> np.ndarray:
    """
    Preprocess an MRI image strictly according to the ML developer's
    ``preprocessing`` block in ``models/model_config.json``.

    Expected config keys:
      - ``input_size``: [height, width]
      - ``color_mode``: "grayscale" | "rgb"
      - ``normalization``: "none" | "0_1" | "minus1_1" | "imagenet" | "zscore"
      - ``channel_order``: "HWC" | "CHW"
      - ``add_batch_dim``: bool (default True)
      - ``dtype``: "float32" | "float16" | "uint8" (default "float32")
    """
    if not preprocessing_config:
        raise PreprocessingConfigError(
            "Missing 'preprocessing' specification in models/model_config.json."
        )

    input_size = preprocessing_config.get("input_size")
    if (
        not isinstance(input_size, list)
        or len(input_size) != 2
        or not all(isinstance(v, int) and v > 0 for v in input_size)
    ):
        raise PreprocessingConfigError(
            "'preprocessing.input_size' must be a two-element list of positive ints [height, width]."
        )

    target_h, target_w = input_size
    color_mode = str(preprocessing_config.get("color_mode", "")).lower()
    if color_mode not in ("grayscale", "rgb"):
        raise PreprocessingConfigError(
            "'preprocessing.color_mode' must be either 'grayscale' or 'rgb'."
        )

    normalization = str(preprocessing_config.get("normalization", "")).lower()
    if normalization not in ("none", "0_1", "minus1_1", "imagenet", "zscore"):
        raise PreprocessingConfigError(
            "'preprocessing.normalization' must be one of: "
            "'none', '0_1', 'minus1_1', 'imagenet', 'zscore'."
        )

    channel_order = str(preprocessing_config.get("channel_order", "HWC")).upper()
    if channel_order not in ("HWC", "CHW"):
        raise PreprocessingConfigError(
            "'preprocessing.channel_order' must be 'HWC' or 'CHW'."
        )

    add_batch_dim = bool(preprocessing_config.get("add_batch_dim", True))
    dtype_name = str(preprocessing_config.get("dtype", "float32")).lower()
    if dtype_name not in ("float32", "float16", "uint8"):
        raise PreprocessingConfigError(
            "'preprocessing.dtype' must be 'float32', 'float16', or 'uint8'."
        )

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if color_mode == "grayscale":
            img = img.convert("L")
        else:
            img = img.convert("RGB")

        img_resized = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
        arr = np.asarray(img_resized, dtype=np.float32)

    if color_mode == "grayscale" and arr.ndim == 2:
        arr = np.expand_dims(arr, axis=-1)

    if normalization == "0_1":
        arr = arr / 255.0
    elif normalization == "minus1_1":
        arr = (arr / 127.5) - 1.0
    elif normalization == "imagenet":
        if color_mode != "rgb":
            raise PreprocessingConfigError(
                "'imagenet' normalization requires 'color_mode': 'rgb'."
            )
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = ((arr / 255.0) - mean) / std
    elif normalization == "zscore":
        std = float(np.std(arr))
        mean = float(np.mean(arr))
        arr = (arr - mean) / (std if std > 1e-6 else 1.0)

    if channel_order == "CHW":
        arr = np.transpose(arr, (2, 0, 1))

    if add_batch_dim:
        arr = np.expand_dims(arr, axis=0)

    dtype_map = {
        "float32": np.float32,
        "float16": np.float16,
        "uint8": np.uint8,
    }
    return arr.astype(dtype_map[dtype_name])
