"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for Brain MRI CNN
-----------------------------------------------------------------------
Computes class-specific activation heatmaps by walking the Sequential
model layers inside tf.GradientTape (compatible with Keras 3).
"""

from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

from src.predict import _load_artifacts, preprocess_single_image


def _find_last_conv_layer(model: tf.keras.Model) -> str:
    """Find the name of the last Conv2D layer in the model."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in the model for Grad-CAM.")


def generate_gradcam(
    image_path: str | Path,
    pred_index: int | None = None,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate Grad-CAM heatmap and overlay for a Brain MRI image.

    Returns:
        (heatmap_rgb, overlay_rgb) as uint8 RGB NumPy arrays sized to the original image.
    """
    model, _ = _load_artifacts()
    last_conv_name = _find_last_conv_layer(model)
    img_tensor = preprocess_single_image(image_path)

    with tf.GradientTape() as tape:
        x = tf.cast(img_tensor, tf.float32)
        conv_outputs = None
        for layer in model.layers:
            x = layer(x, training=False)
            if layer.name == last_conv_name:
                conv_outputs = x
                tape.watch(conv_outputs)

        predictions = x
        if pred_index is None:
            pred_index = int(tf.argmax(predictions[0]))
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    heatmap_np = heatmap.numpy()

    # Load original image in RGB
    orig_bgr = cv2.imread(str(image_path))
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    h, w = orig_rgb.shape[:2]

    # Resize heatmap to original MRI dimensions
    heatmap_resized = cv2.resize(heatmap_np, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    # Apply JET colormap (BGR -> RGB)
    heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color_bgr, cv2.COLOR_BGR2RGB)

    # Blend heatmap with original MRI
    overlay_rgb = cv2.addWeighted(orig_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return heatmap_rgb, overlay_rgb
