"""
Phase 4: AI Model Development (CNN Training)
------------------------------------------
Loads preprocessed Brain MRI data, trains a CNN with EarlyStopping
and ModelCheckpoint, and saves models/brain_mri_model.keras.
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
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history, save_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["accuracy"], label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(history.history["loss"], label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X, y, class_names, _ = load_and_preprocess_dataset(DATASET_DIR, IMAGE_SIZE)
    X_train, X_val, _, y_train, y_val, _ = split_dataset(X, y, random_state=RANDOM_STATE)

    input_shape = (IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    model = build_cnn_model(input_shape, len(class_names))
    model_path = MODELS_DIR / "brain_mri_model.keras"

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=str(model_path), monitor="val_loss", save_best_only=True, verbose=1),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )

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


if __name__ == "__main__":
    main()
