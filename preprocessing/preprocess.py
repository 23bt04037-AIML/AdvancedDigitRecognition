"""
Shared preprocessing utilities used by training and inference.
Handles: MNIST, EMNIST, uploaded images, augmentation, noise injection.
"""
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional
import tensorflow as tf
from tensorflow import keras


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET LOADERS
# ═══════════════════════════════════════════════════════════════════════════════
def load_mnist() -> Tuple:
    """Returns (x_train, y_train), (x_test, y_test) – normalised float32."""
    (x_tr, y_tr), (x_te, y_te) = keras.datasets.mnist.load_data()
    x_tr = x_tr.astype("float32")[..., np.newaxis] / 255.0
    x_te = x_te.astype("float32")[..., np.newaxis] / 255.0
    return (x_tr, y_tr), (x_te, y_te)


def load_emnist_digits() -> Optional[Tuple]:
    """
    Load EMNIST digits split via tensorflow_datasets (if installed).
    Falls back gracefully to None if not available.
    """
    try:
        import tensorflow_datasets as tfds
        ds_tr, ds_te = tfds.load("emnist/digits", split=["train", "test"],
                                  as_supervised=True, batch_size=-1)
        x_tr, y_tr = tfds.as_numpy(ds_tr)
        x_te, y_te = tfds.as_numpy(ds_te)
        x_tr = x_tr.astype("float32")[..., np.newaxis] / 255.0
        x_te = x_te.astype("float32")[..., np.newaxis] / 255.0
        return (x_tr, y_tr), (x_te, y_te)
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE PIPELINE (inference)
# ═══════════════════════════════════════════════════════════════════════════════
def center_crop_digit(img: np.ndarray) -> np.ndarray:
    """
    Find the bounding box of the digit, crop with padding, resize to 20×20,
    then centre it on a 28×28 canvas (MNIST style).
    """
    _, thresh = cv2.threshold(img, 30, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)
    pad = 4
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1 = min(x + w + pad, img.shape[1])
    y1 = min(y + h + pad, img.shape[0])
    cropped = img[y0:y1, x0:x1]
    digit   = cv2.resize(cropped, (20, 20), interpolation=cv2.INTER_AREA)
    canvas  = np.zeros((28, 28), dtype=np.uint8)
    canvas[4:24, 4:24] = digit
    return canvas


def preprocess_pil(pil_img: Image.Image) -> np.ndarray:
    """Full PIL→tensor pipeline for uploaded images."""
    grey   = np.array(pil_img.convert("L"))
    # Invert if mostly white
    if grey.mean() > 127:
        grey = 255 - grey
    centred = center_crop_digit(grey)
    norm    = centred.astype("float32") / 255.0
    return norm.reshape(1, 28, 28, 1)


def preprocess_cv2(bgr: np.ndarray) -> np.ndarray:
    """CV2 BGR array → tensor."""
    grey    = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    if grey.mean() > 127:
        grey = 255 - grey
    grey    = cv2.resize(grey, (28, 28), interpolation=cv2.INTER_AREA)
    centred = center_crop_digit(grey)
    norm    = centred.astype("float32") / 255.0
    return norm.reshape(1, 28, 28, 1)


# ═══════════════════════════════════════════════════════════════════════════════
# AUGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════
def build_augmentation_layer():
    """Keras sequential augmentation layer for training pipeline."""
    return keras.Sequential([
        tf.keras.layers.RandomRotation(factor=0.1),
        tf.keras.layers.RandomZoom(height_factor=0.1, width_factor=0.1),
        tf.keras.layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
    ], name="augmentation")


def inject_gaussian_noise(x: np.ndarray, sigma: float = 0.05) -> np.ndarray:
    return np.clip(x + sigma * np.random.randn(*x.shape), 0.0, 1.0).astype("float32")


def inject_salt_pepper(x: np.ndarray, amount: float = 0.03) -> np.ndarray:
    noisy = x.copy()
    n_salt   = int(amount * x.size * 0.5)
    n_pepper = int(amount * x.size * 0.5)
    idx = [np.random.randint(0, i - 1, n_salt) for i in x.shape]
    noisy[tuple(idx)] = 1.0
    idx = [np.random.randint(0, i - 1, n_pepper) for i in x.shape]
    noisy[tuple(idx)] = 0.0
    return noisy


# ═══════════════════════════════════════════════════════════════════════════════
# ONE-HOT
# ═══════════════════════════════════════════════════════════════════════════════
def one_hot(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    return keras.utils.to_categorical(y, num_classes)
