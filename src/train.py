"""
Phase 4: AI Model Development (CNN Training)
------------------------------------------
<<<<<<< HEAD
This script:
1. Loads the preprocessed Brain MRI dataset (70% train, 15% val, 15% test).
   NOTE: The test set is NOT used during training or model selection.
2. Builds a Convolutional Neural Network (CNN) using TensorFlow/Keras.
3. Trains the model with EarlyStopping and ModelCheckpoint.
4. Saves the best model to models/brain_mri_model.keras.
5. Saves model configuration to models/model_config.json.
6. Plots and saves training/validation accuracy and loss graphs.
=======
Loads preprocessed Brain MRI data, trains a CNN with EarlyStopping
and ModelCheckpoint, and saves models/brain_mri_model.keras.
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from preprocessing import (
    DATASET_DIR,
    IMAGE_SIZE,
    MODELS_DIR,
    RANDOM_STATE,
    load_and_preprocess_dataset,
    split_dataset,
)

BATCH_SIZE = 32
EPOCHS = 20


def build_cnn_model(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
<<<<<<< HEAD
    """
    Build a beginner-friendly Convolutional Neural Network (CNN):
    - Conv2D layers: Scan the MRI image with small filters to detect edges, textures, and patterns.
    - MaxPooling2D layers: Shrink the feature maps to keep the strongest signals and reduce computation.
    - Dense layers: Combine all detected features to make the final class prediction.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Block 1: Low-level features (edges, intensity transitions)
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Block 2: Mid-level features (shapes, tissue textures)
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Block 3: High-level features (complex structural patterns)
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Classifier head
        layers.Flatten(),
        layers.Dropout(0.4),  # Helps prevent overfitting
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])

=======
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history, save_path: Path):
<<<<<<< HEAD
    """Plot training vs validation accuracy and loss."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
=======
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
    ax1.plot(history.history["accuracy"], label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

<<<<<<< HEAD
    # Loss
=======
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
    ax2.plot(history.history["loss"], label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
<<<<<<< HEAD
    print(f"Saved training history plot to {save_path}")
=======
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
<<<<<<< HEAD

    print("Loading dataset for training...")
=======
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
    X, y, class_names, _ = load_and_preprocess_dataset(DATASET_DIR, IMAGE_SIZE)
    X_train, X_val, _, y_train, y_val, _ = split_dataset(X, y, random_state=RANDOM_STATE)

    input_shape = (IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
<<<<<<< HEAD
    num_classes = len(class_names)

    model = build_cnn_model(input_shape, num_classes)
    model.summary()

    model_path = MODELS_DIR / "brain_mri_model.keras"
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print("Starting training...")
    history = model.fit(
        X_train,
        y_train,
=======
    model = build_cnn_model(input_shape, len(class_names))
    model_path = MODELS_DIR / "brain_mri_model.keras"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=str(model_path), monitor="val_loss", save_best_only=True, verbose=1),
    ]

    history = model.fit(
        X_train, y_train,
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )

<<<<<<< HEAD
    # Save model_config.json
    config = {
        "model_path": str(model_path),
        "input_shape": list(input_shape),
        "image_size": list(IMAGE_SIZE),
        "color_mode": "RGB",
        "normalization": "pixel_value / 255.0",
        "class_names": class_names,
        "num_classes": num_classes,
    }
    config_path = MODELS_DIR / "model_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Saved {config_path}")

    plot_training_history(history, MODELS_DIR / "training_history.png")
    print("Phase 4 complete!")
=======
    with open(MODELS_DIR / "model_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_path": str(model_path),
            "input_shape": list(input_shape),
            "image_size": list(IMAGE_SIZE),
            "color_mode": "RGB",
            "normalization": "pixel_value / 255.0",
            "class_names": class_names,
            "num_classes": len(class_names),
        }, f, indent=2)

    plot_training_history(history, MODELS_DIR / "training_history.png")
    print("Training complete!")
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)


if __name__ == "__main__":
    main()
