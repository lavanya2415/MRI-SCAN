"""
Structured Review Summary Generator for Brain MRI Review Assistant
------------------------------------------------------------------
Generates a structured summary based ONLY on actual model outputs
and image metadata. Never invents medical findings.
"""

from datetime import datetime


def generate_review_summary(scan_id: str, prediction: dict, image_meta: dict) -> dict:
    """
    Build a structured radiologist review summary from real prediction output.
    """
    predicted_class = prediction.get("predicted_class", "Unknown")
    model_score = prediction.get("model_score", 0.0)
    review_flag = prediction.get("review_flag", True)

    analysis_status = (
        "Flagged for Radiologist Review"
        if review_flag
        else "No Abnormality Flagged (Routine Review)"
    )

    flagged_slices = (
        f"1 slice flagged (Predicted: {predicted_class}, Uncalibrated Score: {model_score:.2%})"
        if review_flag
        else "0 slices flagged"
    )

    model_observations = (
        f"The CNN model assigned the highest uncalibrated score ({model_score:.2%}) "
        f"to class '{predicted_class}'. Image dimensions: {image_meta.get('width')}x{image_meta.get('height')} px."
    )

    limitations = [
        "Research and radiologist assistance prototype only; NOT a medical diagnosis.",
        "Model score is uncalibrated and does not represent clinical probability.",
        "Evaluated on 2D MRI slices without full 3D volume or patient history.",
    ]

    return {
        "scan_id": scan_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "analysis_status": analysis_status,
        "flagged_slices": flagged_slices,
        "model_observations": model_observations,
        "limitations": limitations,
        "radiologist_review_required": "Yes — all AI outputs require qualified radiologist verification.",
    }
