"""
End-to-End Test Suite for Brain MRI Review Assistant
Tests Stage 1 (MRI Validator) and Stage 2 (CNN Tumor Classifier)
on real dataset images and invalid inputs.
"""

from pathlib import Path
from src.mri_validator import validate_mri_image
from src.predict import predict_mri

DATASET_DIR = Path("dataset/dataset")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def main():
    print("=== 1. Testing Invalid / Non-Existent Image ===")
    res_missing = validate_mri_image("non_existent_file.jpg")
    assert not res_missing["is_valid_mri"], "Missing file should be rejected"
    print(f"Missing file -> status={res_missing['status']}, reason={res_missing['reason']}")

    print("\n=== 2. Testing Valid Brain MRI Images (All 4 Classes) ===")
    for cls in CLASSES:
        sample = sorted((DATASET_DIR / cls).glob("*.jpg"))[0]
        val = validate_mri_image(sample)
        pred = predict_mri(sample)
        print(
            f"Class={cls:10s} | Valid={val['is_valid_mri']} ({val['status']}) | "
            f"Predicted={pred['predicted_class']:10s} | Score={pred['model_score']:.4f} | "
            f"Flag={pred['review_flag']}"
        )
        assert val["is_valid_mri"], f"Valid MRI {sample} was rejected: {val}"

    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
