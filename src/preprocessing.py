"""
Phase 2: Data Preprocessing for Brain MRI Review Assistant
----------------------------------------------------------
<<<<<<< HEAD
This script:
1. Scans the dataset folder for actual class names.
2. Loads each MRI image, checks for corruption, converts BGR -> RGB,
   resizes to 224x224, and normalizes pixel values to [0.0, 1.0].
3. Encodes class labels as integers (0, 1, 2, 3).
4. Splits data into Train (70%), Validation (15%), and Test (15%) sets
   using stratified sampling (since patient IDs are not in filenames).
5. Saves class_names.json and preprocessing_info.json in models/.
=======
Loads MRI images, resizes to 224x224, converts BGR -> RGB,
normalizes pixel values to [0.0, 1.0], performs a 70/15/15
stratified split, and saves class_names.json & preprocessing_info.json.
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
"""

import json
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

<<<<<<< HEAD
# Configuration
DATASET_DIR = Path("dataset/dataset")
MODELS_DIR = Path("models")
IMAGE_SIZE = (224, 224)  # Standard input size (height, width) for CNNs
=======
DATASET_DIR = Path("dataset/dataset")
MODELS_DIR = Path("models")
IMAGE_SIZE = (224, 224)
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
RANDOM_STATE = 42
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_and_preprocess_dataset(dataset_dir: Path, image_size: tuple[int, int]):
<<<<<<< HEAD
    """Load images, resize, convert to RGB, normalize, and encode labels."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    # 1. Discover actual class folders alphabetically
    class_names = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    images = []
    labels = []
    corrupted_files = []

    print(f"Found {len(class_names)} classes: {class_names}")

    # 2. Load and preprocess each image
    for class_name in class_names:
        class_dir = dataset_dir / class_name
        label_idx = class_to_idx[class_name]

        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            # Read image with OpenCV (loads in BGR format)
=======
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
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
            img = cv2.imread(str(img_path))
            if img is None:
                corrupted_files.append(str(img_path))
                continue
<<<<<<< HEAD

            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Resize to target dimensions
            img = cv2.resize(img, image_size, interpolation=cv2.INTER_AREA)
            # Normalize pixel values from [0, 255] to [0.0, 1.0]
            img = img.astype(np.float32) / 255.0

            images.append(img)
            labels.append(label_idx)

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    return X, y, class_names, corrupted_files


def split_dataset(X: np.ndarray, y: np.ndarray, random_state: int = 42):
    """
    Split into Train (70%), Validation (15%), and Test (15%).
    Uses stratified splitting so each split has the same class proportions.
    """
    # First split: 70% train, 30% temp (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )

    # Second split: split the 30% temp evenly into 15% val and 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def save_preprocessing_info(
    models_dir: Path,
    class_names: list[str],
    image_size: tuple[int, int],
    splits: dict,
    corrupted_files: list[str],
):
    """Save class names and preprocessing metadata to JSON files."""
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save class_names.json
    class_names_path = models_dir / "class_names.json"
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    # Save preprocessing_info.json
    info = {
        "image_size": list(image_size),
        "channels": 3,
        "color_mode": "RGB",
        "normalization": "pixel_value / 255.0 (range 0.0 to 1.0)",
        "class_names": class_names,
        "num_classes": len(class_names),
        "split_strategy": "stratified (70% train, 15% val, 15% test) - no patient IDs in filenames",
        "random_state": RANDOM_STATE,
        "splits": splits,
        "corrupted_files_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
    }
    info_path = models_dir / "preprocessing_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"Saved {class_names_path}")
    print(f"Saved {info_path}")


def main():
    print("Starting Phase 2: Data Preprocessing...")
    X, y, class_names, corrupted_files = load_and_preprocess_dataset(
        DATASET_DIR, IMAGE_SIZE
    )
    print(f"Loaded {len(X)} valid images. Corrupted/unreadable: {len(corrupted_files)}")

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X, y, random_state=RANDOM_STATE
    )

    splits = {
        "train_count": int(len(X_train)),
        "val_count": int(len(X_val)),
        "test_count": int(len(X_test)),
        "total_count": int(len(X)),
    }
    print(
        f"Split sizes -> Train: {splits['train_count']}, "
        f"Val: {splits['val_count']}, Test: {splits['test_count']}"
    )

    save_preprocessing_info(MODELS_DIR, class_names, IMAGE_SIZE, splits, corrupted_files)
    print("Phase 2 complete!")
=======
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
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, random_state=RANDOM_STATE)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODELS_DIR / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"Saved models/class_names.json ({len(X)} images)")
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)


if __name__ == "__main__":
    main()
