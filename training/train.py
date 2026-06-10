"""
Training pipeline for ALL CNN architectures.

Usage:
    python -m training.train
    python -m training.train --model cnn_small --epochs 20 --optimizer adam
"""
import argparse, json, time, logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path("models");  MODELS_DIR.mkdir(exist_ok=True)
PLOTS_DIR  = Path("frontend/static/plots"); PLOTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR   = Path("logs"); LOGS_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════════
def load_mnist():
    (x_tr, y_tr), (x_te, y_te) = keras.datasets.mnist.load_data()
    x_tr = x_tr.astype("float32")[..., np.newaxis] / 255.0
    x_te = x_te.astype("float32")[..., np.newaxis] / 255.0
    return (x_tr, y_tr, keras.utils.to_categorical(y_tr, 10)), \
           (x_te, y_te, keras.utils.to_categorical(y_te, 10))


def make_augmentation_dataset(x, y_cat, batch_size=256):
    """Fast tf.data augmentation pipeline with parallel CPU execution."""
    aug = keras.Sequential([
        tf.keras.layers.RandomRotation(0.08),   # lightweight ops only
        tf.keras.layers.RandomZoom(0.08),
    ], name="aug")

    ds = tf.data.Dataset.from_tensor_slices((x, y_cat))
    ds = ds.cache()
    ds = ds.shuffle(len(x), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda imgs, labels: (aug(imgs, training=True), labels),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def inject_noise(x, factor=0.05):
    return np.clip(x + factor * np.random.randn(*x.shape), 0, 1).astype("float32")


# ═══════════════════════════════════════════════════════════════════════════════
# ARCHITECTURES
# ═══════════════════════════════════════════════════════════════════════════════
def cnn_small(input_shape=(28, 28, 1), num_classes=10):
    return keras.Sequential([
        layers.Input(input_shape),
        layers.Conv2D(32, 3, padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D(2), layers.Dropout(0.25),
        layers.Conv2D(64, 3, padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D(2), layers.Dropout(0.25),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"), layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="cnn_small")


def cnn_medium(input_shape=(28, 28, 1), num_classes=10):
    return keras.Sequential([
        layers.Input(input_shape),
        layers.Conv2D(32, 3, padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.Conv2D(32, 3, padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D(2), layers.Dropout(0.25),
        layers.Conv2D(64, 3, padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.Conv2D(64, 3, padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D(2), layers.Dropout(0.25),
        layers.Conv2D(128, 3, padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"), layers.Dropout(0.5),
        layers.Dense(128, activation="relu"), layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ], name="cnn_medium")


def cnn_deep(input_shape=(28, 28, 1), num_classes=10):
    inp = layers.Input(input_shape)
    def conv_bn_relu(x, filters, kernel=3):
        x = layers.Conv2D(filters, kernel, padding="same")(x)
        x = layers.BatchNormalization()(x)
        return layers.Activation("relu")(x)
    x = conv_bn_relu(inp, 32); x = conv_bn_relu(x, 32)
    x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.2)(x)
    x = conv_bn_relu(x, 64);  x = conv_bn_relu(x, 64)
    x = layers.MaxPooling2D(2)(x); x = layers.Dropout(0.2)(x)
    x = conv_bn_relu(x, 128); x = conv_bn_relu(x, 128)
    x = layers.Dropout(0.2)(x)
    x = conv_bn_relu(x, 256)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu")(x); x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x); x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="cnn_deep")


BUILDERS = {"cnn_small": cnn_small, "cnn_medium": cnn_medium, "cnn_deep": cnn_deep}
OPTIMIZER_MAP = {
    "adam":    lambda: keras.optimizers.Adam(1e-3),
    "rmsprop": lambda: keras.optimizers.RMSprop(1e-3),
    "nadam":   lambda: keras.optimizers.Nadam(1e-3),
}


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def get_callbacks(name):
    cbs = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=3, min_lr=1e-7, verbose=1),
        # NOTE: ModelCheckpoint removed — saving .keras files to OneDrive
        # causes file-lock sync delays that make every other epoch ~200s slower.
    ]
    try:
        import tensorboard  # noqa: F401
        cbs.append(keras.callbacks.TensorBoard(log_dir=str(LOGS_DIR / name),
                                               histogram_freq=0))
    except ImportError:
        pass
    return cbs


def train_one(model_name, optimizer_name, epochs, batch_size,
              x_tr, y_tr, y_tr_cat, x_te, y_te, y_te_cat):
    """Train a single model+optimizer combination.
    Artifacts saved as <model>_<optimizer>.keras / <model>_<optimizer>_metrics.json
    """
    run_name = f"{model_name}_{optimizer_name}"
    model = BUILDERS[model_name]()
    model.compile(
        optimizer=OPTIMIZER_MAP[optimizer_name](),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # On CPU: use a stratified 15k subset (4x fewer steps, same class balance).
    # On GPU: use the full 60k dataset.
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        from sklearn.utils import resample
        n = 15_000
        x_tr_use, y_tr_use, y_cat_use = resample(
            x_tr, y_tr, y_tr_cat, n_samples=n, stratify=y_tr, random_state=42)
        logger.info(f"CPU mode: using {n} training samples (stratified subset)")
    else:
        x_tr_use, y_cat_use = x_tr, y_tr_cat

    t0 = time.time()
    hist = model.fit(
        x_tr_use, y_cat_use,
        validation_data=(x_te, y_te_cat),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=get_callbacks(run_name),
        verbose=1,
    )
    elapsed = time.time() - t0
    model.save(str(MODELS_DIR / f"{run_name}.keras"))
    logger.info(f"Saved {run_name}.keras  ({elapsed:.0f}s)")
    return model, hist, elapsed


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION & PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate(model, name, x_te, y_te, y_te_cat):
    proba   = model.predict(x_te, verbose=0)
    y_pred  = proba.argmax(axis=1)
    report  = classification_report(y_te, y_pred, digits=4, output_dict=True)
    cm      = confusion_matrix(y_te, y_pred)
    y_bin   = label_binarize(y_te, classes=list(range(10)))
    auc_roc = roc_auc_score(y_bin, proba, multi_class="ovr", average="macro")
    metrics = {
        "model": name,
        "accuracy":       report["accuracy"],
        "macro_precision":report["macro avg"]["precision"],
        "macro_recall":   report["macro avg"]["recall"],
        "macro_f1":       report["macro avg"]["f1-score"],
        "auc_roc":        auc_roc,
        "confusion_matrix": cm.tolist(),
        "parameters":     model.count_params(),
    }
    (MODELS_DIR / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def plot_history(hist, name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    ax1.plot(hist.history["accuracy"],     label="Train", lw=2)
    ax1.plot(hist.history["val_accuracy"], label="Val",   lw=2)
    ax1.set(title=f"{name} – Accuracy", xlabel="Epoch", ylabel="Accuracy"); ax1.legend(); ax1.grid(alpha=.3)
    ax2.plot(hist.history["loss"],     label="Train", lw=2)
    ax2.plot(hist.history["val_loss"], label="Val",   lw=2)
    ax2.set(title=f"{name} – Loss", xlabel="Epoch", ylabel="Loss"); ax2.legend(); ax2.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{name}_training_curves.png", dpi=130, bbox_inches="tight")
    plt.close()


def plot_cm(cm_list, name):
    cm = np.array(cm_list)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=range(10), yticklabels=range(10), ax=ax, linewidths=.4)
    ax.set(title=f"{name} – Confusion Matrix", xlabel="Predicted", ylabel="True")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{name}_confusion_matrix.png", dpi=130, bbox_inches="tight")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
# Default epochs per model when running the full grid
_MODEL_EPOCHS = {
    "cnn_small":  10,
    "cnn_medium": 10,
    "cnn_deep":   15,
}


def build_grid(model_filter, optimizer_filter, epochs, batch_size):
    """Return list of (model_name, optimizer_name, epochs, batch_size) tuples
    for the full cross-product (or a filtered subset)."""
    models = list(BUILDERS.keys())    if model_filter    == "all" else [model_filter]
    opts   = list(OPTIMIZER_MAP.keys()) if optimizer_filter == "all" else [optimizer_filter]
    configs = []
    for m in models:
        ep = _MODEL_EPOCHS.get(m, epochs)
        for o in opts:
            configs.append((m, o, ep, batch_size))
    return configs


def main(args):
    logger.info("Loading MNIST …")
    (x_tr, y_tr, y_tr_cat), (x_te, y_te, y_te_cat) = load_mnist()

    configs = build_grid(args.model, args.optimizer, args.epochs, args.batch_size)
    logger.info(f"Grid: {len(configs)} run(s) scheduled")
    for m, o, ep, bs in configs:
        logger.info(f"  {m} × {o}  epochs={ep}")

    all_metrics = []
    for name, opt, ep, bs in configs:
        run_name = f"{name}_{opt}"
        logger.info(f"\n{'='*60}\nTraining {name} | optimizer={opt} | epochs={ep}\n{'='*60}")
        model, hist, elapsed = train_one(
            name, opt, ep, bs, x_tr, y_tr, y_tr_cat, x_te, y_te, y_te_cat)
        metrics = evaluate(model, run_name, x_te, y_te, y_te_cat)
        metrics["model"]     = name
        metrics["optimizer"] = opt
        metrics["training_time_seconds"] = round(elapsed, 1)
        all_metrics.append(metrics)
        plot_history(hist, run_name)
        plot_cm(metrics["confusion_matrix"], run_name)
        logger.info(f"  acc={metrics['accuracy']:.4f}  f1={metrics['macro_f1']:.4f}  "
                    f"auc={metrics['auc_roc']:.4f}")

    df = pd.DataFrame([{k: v for k, v in m.items() if k != "confusion_matrix"}
                       for m in all_metrics])
    df.to_csv(MODELS_DIR / "training_summary.csv", index=False)
    logger.info(f"\nFull grid summary:\n{df.to_string(index=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train CNN models on MNIST.")
    ap.add_argument("--model",      default="all",
                    choices=list(BUILDERS.keys()) + ["all"],
                    help="Model to train, or 'all' for every model (default: all)")
    ap.add_argument("--optimizer",  default="all",
                    choices=list(OPTIMIZER_MAP.keys()) + ["all"],
                    help="Optimizer to use, or 'all' for every optimizer (default: all)")
    ap.add_argument("--epochs",     type=int, default=25,
                    help="Epochs (only used when model != all)")
    ap.add_argument("--batch-size", type=int, default=128)
    main(ap.parse_args())
