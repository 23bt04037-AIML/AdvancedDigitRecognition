"""
Transfer learning with MobileNetV2 and ResNet50 on MNIST-28x28.
Both models are adapted for grayscale 28x28→32x32 upscaled input.

Usage: python -m training.transfer_learning [--model mobilenetv2|resnet50|both]
"""
import argparse, json, logging, time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

from training.train import load_mnist

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
MODELS_DIR = Path("models"); MODELS_DIR.mkdir(exist_ok=True)
PLOTS_DIR  = Path("frontend/static/plots"); PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_for_transfer(x):
    """Upsample 28×28 grey → 32×32 RGB for pre-trained backbones."""
    x_rgb = np.repeat(x, 3, axis=-1)            # (N, 28, 28, 3)
    x_up  = tf.image.resize(x_rgb, (32, 32))    # MobileNetV2 min=32
    x_up  = tf.keras.applications.mobilenet_v2.preprocess_input(x_up * 255)
    return x_up.numpy()


def build_mobilenetv2(num_classes=10):
    base = keras.applications.MobileNetV2(
        include_top=False, weights="imagenet",
        input_shape=(32, 32, 3), pooling="avg",
    )
    base.trainable = False   # Phase 1: feature extraction
    inp = layers.Input((32, 32, 3))
    x   = base(inp, training=False)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="mobilenetv2")


def build_resnet50(num_classes=10):
    base = keras.applications.ResNet50(
        include_top=False, weights="imagenet",
        input_shape=(32, 32, 3), pooling="avg",
    )
    base.trainable = False
    inp = layers.Input((32, 32, 3))
    x   = base(inp, training=False)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="resnet50")


def train_transfer(model, name, x_tr, y_tr_cat, x_te, y_te_cat):
    cb = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-7),
    ]
    # Phase 1: Train head only
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    t0   = time.time()
    hist = model.fit(x_tr, y_tr_cat, validation_data=(x_te, y_te_cat),
                     epochs=10, batch_size=128, callbacks=cb, verbose=1)

    # Phase 2: Fine-tune last 20 layers of base
    model.layers[1].trainable = True
    for layer in model.layers[1].layers[:-20]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-5),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    hist2 = model.fit(x_tr, y_tr_cat, validation_data=(x_te, y_te_cat),
                      epochs=10, batch_size=64, callbacks=cb, verbose=1)

    elapsed = time.time() - t0
    model.save(str(MODELS_DIR / f"{name}.keras"))
    return hist, hist2, elapsed


def run(model_choice="both"):
    logger.info("Loading MNIST …")
    (x_tr, y_tr, y_tr_cat), (x_te, y_te, y_te_cat) = load_mnist()
    logger.info("Preprocessing for transfer models …")
    x_tr_t = preprocess_for_transfer(x_tr)
    x_te_t = preprocess_for_transfer(x_te)

    todo = []
    if model_choice in ("mobilenetv2", "both"):
        todo.append(("mobilenetv2", build_mobilenetv2()))
    if model_choice in ("resnet50", "both"):
        todo.append(("resnet50", build_resnet50()))

    for name, model in todo:
        logger.info(f"\nTraining {name} …")
        h1, h2, elapsed = train_transfer(model, name, x_tr_t, y_tr_cat, x_te_t, y_te_cat)

        proba  = model.predict(x_te_t, verbose=0)
        y_pred = proba.argmax(axis=1)
        y_bin  = label_binarize(y_te, classes=list(range(10)))

        metrics = {
            "model":            name,
            "test_accuracy":    accuracy_score(y_te, y_pred),
            "macro_f1":         f1_score(y_te, y_pred, average="macro"),
            "auc_roc":          roc_auc_score(y_bin, proba, multi_class="ovr", average="macro"),
            "training_time_s":  round(elapsed, 1),
        }
        (MODELS_DIR / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
        logger.info(json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                for k, v in metrics.items()}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="both",
                    choices=["mobilenetv2", "resnet50", "both"])
    run(ap.parse_args().model)
