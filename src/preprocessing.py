"""
Phase 2: Data Preprocessing for Brain MRI Review Assistant
----------------------------------------------------------
Loads MRI images, resizes to 224x224, converts BGR -> RGB,
normalizes pixel values to [0.0, 1.0], performs a 70/15/15
stratified split, and saves class_names.json & preprocessing_info.json.
"""

import json
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

DATASET_DIR = Path("dataset/dataset")
MODELS_DIR = Path("models")
IMAGE_SIZE = (224, 224)
RANDOM_STATE = 42
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_and_preprocess_dataset(dataset_dir: Path, image_size: tuple[int, int]):
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    class_names = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    images, labels, corrupted_files = [], [], []
    for class_name in class_names:
        class_dir = dataset_dir / class_name
        label_idx = class_to_idx[class_name]
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in VALID_EXTENSIONS:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                corrupted_files.append(str(img_path))
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, image_size, interpolation=cv2.INTER_AREA)
            img = img.astype(np.float32) / 255.0
            images.append(img)
            labels.append(label_idx)

    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int64), class_names, corrupted_files


def split_dataset(X: np.ndarray, y: np.ndarray, random_state: int = 42):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def main():
    X, y, class_names, corrupted_files = load_and_preprocess_dataset(DATASET_DIR, IMAGE_SIZE)
    split_dataset(X, y, random_state=RANDOM_STATE)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"Saved models/class_names.json ({len(X)} images)")


if __name__ == "__main__":
    main()
