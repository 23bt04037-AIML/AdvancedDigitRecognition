"""
Core AI inference service:
  - Lazy model loading registry
  - Image preprocessing
  - Prediction with confidence + top-3
  - Grad-CAM heatmap generation
"""
import os, time, uuid, logging
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf
from pathlib import Path
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)

MODELS_DIR   = Path(os.getenv("MODELS_DIR", "models"))
HEATMAPS_DIR = Path("frontend/static/heatmaps")
UPLOADS_DIR  = Path("frontend/static/uploads")
for d in (HEATMAPS_DIR, UPLOADS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ── Model Registry (singleton, lazy-load) ────────────────────────────────────
class _ModelRegistry:
    _models: Dict[str, tf.keras.Model] = {}

    def get(self, name: str) -> Optional[tf.keras.Model]:
        if name in self._models:
            return self._models[name]
        # Build candidate list: exact name first, then common optimizer suffixes
        candidates = [name] + [f"{name}_{opt}" for opt in ("adam", "nadam", "rmsprop", "sgd")]
        for candidate in candidates:
            for ext in (".keras", ".h5"):
                p = MODELS_DIR / f"{candidate}{ext}"
                if p.exists():
                    logger.info(f"Loading model: {p}  (requested: {name})")
                    m = tf.keras.models.load_model(str(p))
                    self._models[name] = m  # cache under the requested name
                    return m
        logger.error(f"Model '{name}' not found in {MODELS_DIR}")
        return None

    def available(self) -> List[str]:
        names = set()
        for ext in (".keras", ".h5"):
            for p in MODELS_DIR.glob(f"*{ext}"):
                names.add(p.stem)
        return sorted(names)


registry = _ModelRegistry()


# ── Image pre-processing ─────────────────────────────────────────────────────
def preprocess_image(
    img: np.ndarray,
    target_h: int = 28,
    target_w: int = 28,
    target_c: int = 1,
) -> np.ndarray:
    """
    Resize and normalise `img` to exactly (1, target_h, target_w, target_c).

    - target_c == 1  → convert to grayscale, normalise [0,1], MNIST polarity
    - target_c == 3  → keep/convert to BGR,  normalise [-1,1] (MobileNet style)
    """
    if target_c == 1:
        # Grayscale path (CNN models)
        if img.ndim == 3:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            elif img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img.astype(np.float32), (target_w, target_h),
                         interpolation=cv2.INTER_AREA)
        if img.mean() > 127:          # white-background → invert
            img = 255.0 - img
        img = img / 255.0
        return img.reshape(1, target_h, target_w, 1).astype(np.float32)
    else:
        # RGB / 3-channel path (transfer-learning models)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = cv2.resize(img.astype(np.float32), (target_w, target_h),
                         interpolation=cv2.INTER_AREA)
        img = (img / 127.5) - 1.0    # [-1, 1]  (MobileNetV2 / ResNet50)
        return img.reshape(1, target_h, target_w, target_c).astype(np.float32)


def _model_input_shape(model: tf.keras.Model):
    """Return (H, W, C) from the model's first input layer."""
    shape = model.input_shape          # e.g. (None, 32, 32, 3)
    return int(shape[1]), int(shape[2]), int(shape[3])


def pil_to_numpy(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL image to numpy BGR/grey array."""
    return np.array(pil_img.convert("RGB"))[:, :, ::-1]  # PIL RGB -> CV2 BGR


# ── Prediction ────────────────────────────────────────────────────────────────
def predict(image_array: np.ndarray, model_name: str = "cnn_medium") -> Dict[str, Any]:
    """
    Run inference and return structured result dict.
    Raises ValueError if model not found.
    """
    t0 = time.time()
    model = registry.get(model_name)
    if model is None:
        raise ValueError(f"Model '{model_name}' not available. Train it first.")

    h, w, c = _model_input_shape(model)
    tensor = preprocess_image(image_array, h, w, c)
    logger.info(f"[predict] model={model_name!r}  model_expects=({h},{w},{c})  "
                f"input.shape={image_array.shape}  tensor.shape={tensor.shape}")
    proba  = model.predict(tensor, verbose=0)[0]            # shape (10,)

    pred_idx = int(np.argmax(proba))
    confidence = float(proba[pred_idx])

    top3_idx = np.argsort(proba)[-3:][::-1]
    top3 = [{"digit": int(i), "confidence": round(float(proba[i]) * 100, 2)}
            for i in top3_idx]

    return {
        "predicted_digit":  pred_idx,
        "confidence":        round(confidence * 100, 2),
        "top3_predictions":  top3,
        "all_probabilities": [round(float(p) * 100, 2) for p in proba],
        "processing_time_ms": round((time.time() - t0) * 1000, 2),
        "model_used":         model_name,
    }


# ── Grad-CAM ──────────────────────────────────────────────────────────────────
def generate_gradcam(
    image_array: np.ndarray,
    model_name: str = "cnn_medium",
    pred_index: Optional[int] = None,
) -> Optional[str]:
    """
    Generate Grad-CAM overlay using fully eager execution (no sub-model build).
    Works with both Functional and Sequential Keras models.
    Returns None on any failure (non-fatal).
    """
    try:
        model = registry.get(model_name)
        if model is None:
            return None

        h, w, c = _model_input_shape(model)
        tensor = tf.cast(preprocess_image(image_array, h, w, c), tf.float32)

        # Find last Conv2D layer index
        conv_layer_idx = None
        conv_layer = None
        for i, layer in enumerate(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                conv_layer_idx = i
                conv_layer = layer

        if conv_layer is None:
            logger.warning("No Conv2D layer found; skipping Grad-CAM.")
            return None

        # Run eagerly: step through layers manually, record conv output
        with tf.GradientTape() as tape:
            x = tensor
            conv_out = None
            for i, layer in enumerate(model.layers):
                x = layer(x, training=False)
                if i == conv_layer_idx:
                    conv_out = x
                    tape.watch(conv_out)
            preds = x  # final output after all layers

            if pred_index is None:
                pred_index = int(tf.argmax(preds[0]))
            class_score = preds[:, pred_index]

        grads   = tape.gradient(class_score, conv_out)
        pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.nn.relu(conv_out[0] @ pooled[..., tf.newaxis])
        heatmap = tf.squeeze(heatmap).numpy()
        if heatmap.ndim == 0:
            heatmap = np.array([[float(heatmap)]])
        heatmap /= (heatmap.max() + 1e-8)

        # Build overlay
        if c == 3:
            orig_rgb = np.uint8((tensor.numpy()[0] + 1.0) * 127.5)
        else:
            orig_grey = (tensor.numpy()[0, :, :, 0] * 255).astype(np.uint8)
            orig_rgb  = cv2.cvtColor(orig_grey, cv2.COLOR_GRAY2RGB)

        h_resized = cv2.resize(heatmap, (w, h))
        h_colored = cv2.applyColorMap(np.uint8(255 * h_resized), cv2.COLORMAP_JET)
        overlay   = cv2.addWeighted(orig_rgb, 0.55, h_colored, 0.45, 0)
        overlay   = cv2.resize(overlay, (224, 224), interpolation=cv2.INTER_NEAREST)

        fname    = f"gradcam_{uuid.uuid4().hex[:10]}.png"
        out_path = HEATMAPS_DIR / fname
        cv2.imwrite(str(out_path), overlay)
        return f"static/heatmaps/{fname}"

    except Exception as exc:
        logger.error(f"Grad-CAM failed: {exc}")
        return None


# ── Saliency Map (vanilla gradients) ─────────────────────────────────────────
def generate_saliency(
    image_array: np.ndarray,
    model_name: str = "cnn_medium",
) -> Optional[str]:
    """Vanilla gradient saliency map."""
    try:
        model = registry.get(model_name)
        if model is None:
            return None

        h, w, c = _model_input_shape(model)
        tensor = tf.Variable(preprocess_image(image_array, h, w, c), dtype=tf.float32)
        with tf.GradientTape() as tape:
            preds = model(tensor)
            top_class = tf.argmax(preds[0])
            class_score = preds[:, top_class]

        # Average over channel dim for multi-channel tensors
        g = tape.gradient(class_score, tensor)[0].numpy()  # (H, W, C) or (H, W)
        grads    = g.mean(axis=-1) if g.ndim == 3 else g
        saliency = np.abs(grads)
        saliency = (saliency - saliency.min()) / (saliency.max() + 1e-8)
        saliency_img = cv2.applyColorMap(
            np.uint8(255 * cv2.resize(saliency, (224, 224))), cv2.COLORMAP_HOT
        )
        fname    = f"saliency_{uuid.uuid4().hex[:10]}.png"
        out_path = HEATMAPS_DIR / fname
        cv2.imwrite(str(out_path), saliency_img)
        return f"static/heatmaps/{fname}"

    except Exception as exc:
        logger.error(f"Saliency map failed: {exc}")
        return None


# ── LIME (Local Interpretable Model-Agnostic Explanations) ─────────────────────
def generate_lime(
    image_array: np.ndarray,
    model_name: str = "cnn_medium",
) -> Optional[str]:
    """Generate LIME explanation overlay."""
    try:
        from lime import lime_image
        from skimage.segmentation import mark_boundaries

        model = registry.get(model_name)
        if model is None:
            return None

        h, w, c = _model_input_shape(model)
        tensor = preprocess_image(image_array, h, w, c)

        def predict_fn(images):
            # images shape: (batch_size, H, W, 3) 
            batch = []
            for img in images:
                if img.max() > 1.0:
                    img = img / 255.0
                if c == 1:
                    gray = cv2.cvtColor(np.float32(img), cv2.COLOR_RGB2GRAY)
                    batch.append(gray.reshape(h, w, 1))
                else:
                    batch.append((img * 2.0) - 1.0)
            batch = np.array(batch, dtype=np.float32)
            return model.predict(batch, verbose=0)

        explainer = lime_image.LimeImageExplainer()
        
        # Prepare input for explainer (H, W, 3) [0, 1]
        if c == 3:
            lime_input = (tensor[0] + 1.0) / 2.0
        else:
            lime_input = np.repeat(tensor[0], 3, axis=-1)
            
        explanation = explainer.explain_instance(
            lime_input.astype('double'), 
            predict_fn, 
            top_labels=1, 
            hide_color=0, 
            num_samples=300  # Kept small for speed
        )
        
        top_pred = explanation.top_labels[0]
        temp, mask = explanation.get_image_and_mask(top_pred, positive_only=False, num_features=5, hide_rest=False)
        
        # Draw boundaries
        img_boundry = mark_boundaries(temp, mask)
        img_boundry = (img_boundry * 255).astype(np.uint8)
        img_boundry = cv2.cvtColor(img_boundry, cv2.COLOR_RGB2BGR)
        
        overlay = cv2.resize(img_boundry, (224, 224), interpolation=cv2.INTER_NEAREST)

        fname    = f"lime_{uuid.uuid4().hex[:10]}.png"
        out_path = HEATMAPS_DIR / fname
        cv2.imwrite(str(out_path), overlay)
        return f"static/heatmaps/{fname}"
        
    except Exception as exc:
        logger.error(f"LIME failed: {exc}")
        return None


# ── FGSM Adversarial Attack ──────────────────────────────────────────────────
def generate_fgsm_attack(
    image_array: np.ndarray,
    epsilon: float,
    model_name: str = "cnn_medium",
) -> Optional[Dict[str, Any]]:
    """
    Apply FGSM noise to the input image.
    Returns dict containing the adversarial image path and new prediction info.
    """
    try:
        model = registry.get(model_name)
        if model is None:
            return None

        h, w, c = _model_input_shape(model)
        tensor = tf.Variable(preprocess_image(image_array, h, w, c), dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            tape.watch(tensor)
            preds = model(tensor)
            orig_class = tf.argmax(preds, axis=-1)
            loss = tf.keras.losses.sparse_categorical_crossentropy(orig_class, preds)
        
        gradient = tape.gradient(loss, tensor)
        signed_grad = tf.sign(gradient)
        
        # Create adversarial example
        adv_x = tensor + (epsilon * signed_grad)
        
        if c == 1:
            adv_x = tf.clip_by_value(adv_x, 0.0, 1.0)
        else:
            adv_x = tf.clip_by_value(adv_x, -1.0, 1.0)
            
        adv_preds = model.predict(adv_x, verbose=0)[0]
        new_class = int(np.argmax(adv_preds))
        new_conf = float(adv_preds[new_class])
        
        adv_x_np = adv_x.numpy()[0]
        if c == 3:
            adv_img = np.uint8((adv_x_np + 1.0) * 127.5)
        else:
            adv_grey = (adv_x_np[:, :, 0] * 255).astype(np.uint8)
            adv_img = cv2.cvtColor(adv_grey, cv2.COLOR_GRAY2BGR)
            
        fname = f"adv_{uuid.uuid4().hex[:10]}.png"
        out_path = UPLOADS_DIR / fname
        cv2.imwrite(str(out_path), adv_img)
        
        return {
            "adversarial_image_path": f"static/uploads/{fname}",
            "original_digit": int(orig_class[0]),
            "predicted_digit": new_class,
            "confidence": round(new_conf * 100, 2)
        }
        
    except Exception as exc:
        logger.error(f"FGSM failed: {exc}")
        raise
