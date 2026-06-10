"""
Streamlit frontend for Advanced Digit Recognition.
Replaces the HTML/CSS/JS frontend with a pure-Python Streamlit UI.

Run with:
    venv\\Scripts\\streamlit.exe run streamlit_app.py
"""

import os, sys, json, uuid, io
from pathlib import Path

# ── Make sure project root is on the path ────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)          # prediction_service uses relative paths (models/, etc.)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import streamlit as st
from streamlit_drawable_canvas import st_canvas

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DigitAI – Advanced Digit Recognition",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS (Minimal Light Theme) ────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }

/* Prediction result box */
.pred-box {
    background: #EFF6FF;
    border: 2px solid #2563EB;
    border-radius: 14px;
    padding: 1.5rem;
    text-align: center;
    margin-bottom: 1rem;
}
.pred-digit { font-size: 5rem; font-weight: 800; color: #1D4ED8; line-height: 1; }
.pred-label { color: #475569; font-size: 0.85rem; margin-top: 0.3rem; }
.conf-pill {
    display: inline-block; padding: 0.3rem 1.1rem;
    border-radius: 999px; font-weight: 600; font-size: 0.95rem; margin-top: 0.6rem;
}
.high { background: #DCFCE7; color: #166534; border: 1px solid #4ADE80; }
.mid  { background: #FEF9C3; color: #854D0E; border: 1px solid #FACC15; }
.low  { background: #FEE2E2; color: #991B1B; border: 1px solid #F87171; }

/* Section headings */
.section-title {
    font-size: 1rem; font-weight: 600; color: #1E3A8A;
    border-left: 4px solid #2563EB;
    padding-left: 0.6rem; margin: 1.2rem 0 0.5rem;
}
</style>
""", unsafe_allow_html=True)


# ── Lazy imports (heavy – cached) ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading prediction engine…")
def load_prediction_service():
    from backend.services.prediction_service import predict, generate_gradcam, generate_lime, generate_fgsm_attack, registry
    return predict, generate_gradcam, generate_lime, generate_fgsm_attack, registry


@st.cache_resource(show_spinner="Connecting to database…")
def load_db():
    from backend.database.db import SessionLocal, create_tables, check_connection
    check_connection()
    create_tables()
    return SessionLocal


# ── Available models ──────────────────────────────────────────────────────────
MODELS_DIR = ROOT / "models"
AVAILABLE_MODELS = sorted(
    {p.stem.split("_adam")[0].split("_nadam")[0].split("_rmsprop")[0]
     for p in MODELS_DIR.glob("*.keras")
     if not p.stem.endswith(("_best",))},
) or ["cnn_medium"]

MODEL_LABELS = {
    "cnn_small":    "CNN Small  (lightweight)",
    "cnn_medium":   "CNN Medium (balanced) ✦",
    "cnn_deep":     "CNN Deep   (highest accuracy)",
    "mobilenetv2":  "MobileNetV2 (transfer learning)",
    "resnet50":     "ResNet50    (transfer learning)",
}


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT
# ═════════════════════════════════════════════════════════════════════════════
def page_predict():
    st.markdown("## ✏️ Predict a Digit")
    st.markdown("Draw a digit on the canvas **or** upload an image, then click **Predict**.")

    col_left, col_right = st.columns([1, 1], gap="large")

    # ── LEFT: input ───────────────────────────────────────────────────────────
    with col_left:
        input_tab, upload_tab = st.tabs(["🖊️ Draw", "📁 Upload"])

        # Draw tab
        with input_tab:
            st.markdown('<div class="section-title">Draw a digit (0–9)</div>', unsafe_allow_html=True)
            brush = st.slider("Brush size", 8, 30, 16, label_visibility="collapsed")
            canvas_result = st_canvas(
                fill_color="rgba(255,255,255,0)",
                stroke_width=brush,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280, width=280,
                drawing_mode="freedraw",
                key="canvas",
            )
            input_image = None
            if canvas_result.image_data is not None:
                img_arr = canvas_result.image_data.astype(np.uint8)
                if img_arr.max() > 0:
                    input_image = img_arr
            input_type = "canvas"

        # Upload tab
        with upload_tab:
            st.markdown('<div class="section-title">Upload an image</div>', unsafe_allow_html=True)
            uploaded = st.file_uploader("Choose image", type=["png","jpg","jpeg","bmp","webp"],
                                        label_visibility="collapsed")
            if uploaded:
                pil_img = Image.open(uploaded).convert("RGB")
                st.image(pil_img, caption="Uploaded image", width=280)
                input_image = np.array(pil_img)[:, :, ::-1]   # RGB → BGR
                input_type  = "upload"

        # ── Model selector & options ──────────────────────────────────────────
        st.markdown('<div class="section-title">Model & Options</div>', unsafe_allow_html=True)
        selected_model = st.selectbox(
            "Model",
            options=AVAILABLE_MODELS,
            format_func=lambda m: MODEL_LABELS.get(m, m),
            index=min(1, len(AVAILABLE_MODELS)-1),
            label_visibility="collapsed",
        )
        xai_on = st.checkbox("Show visual heatmaps of feature activations for each prediction.", value=True)

        predict_btn = st.button("🔮  Predict Digit", type="primary", use_container_width=True,
                                disabled=(input_image is None))

    # ── RIGHT: results ────────────────────────────────────────────────────────
    with col_right:
        if predict_btn and input_image is not None:
            with st.spinner("Running inference…"):
                try:
                    predict_fn, gradcam_fn, lime_fn, fgsm_fn, registry = load_prediction_service()
                    result = predict_fn(input_image, selected_model)
                    st.session_state["last_result"]     = result
                    st.session_state["last_image"]      = input_image
                    st.session_state["last_model"]      = selected_model
                    st.session_state["last_input_type"] = input_type
                    st.session_state["xai_on"]          = xai_on

                    # XAI
                    if xai_on:
                        st.session_state["gradcam_path"]  = gradcam_fn(input_image, selected_model)
                        st.session_state["lime_path"]     = lime_fn(input_image, selected_model)

                    # Save to DB
                    _save_prediction(result, input_image, input_type, xai_on)

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

        result = st.session_state.get("last_result")
        if result:
            _render_results(result)
        else:
            st.info("👈 Draw or upload a digit, then click **Predict Digit**.")


def _render_results(result):
    digit  = result["predicted_digit"]
    conf   = result["confidence"]
    top3   = result["top3_predictions"]
    probs  = result["all_probabilities"]
    ms     = result["processing_time_ms"]
    model  = result["model_used"]

    pill_cls = "high" if conf >= 85 else "mid" if conf >= 60 else "low"
    st.markdown(f"""
    <div class="pred-box">
      <div class="pred-digit">{digit}</div>
      <div class="pred-label">Predicted Digit</div>
      <div class="conf-pill {pill_cls}">{conf:.1f}% confidence</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.metric("⚡ Processing time", f"{ms:.1f} ms")
    c2.metric("🤖 Model", model)

    # Top-3
    st.markdown('<div class="section-title">Top-3 Predictions</div>', unsafe_allow_html=True)
    t_cols = st.columns(3)
    for i, pred in enumerate(top3[:3]):
        with t_cols[i]:
            st.metric(f"#{i+1}  Digit {pred['digit']}", f"{pred['confidence']:.1f}%")

    # All probabilities bar chart
    st.markdown('<div class="section-title">All Class Probabilities</div>', unsafe_allow_html=True)
    colors = ["#4a9eff" if i == result["predicted_digit"] else "#3a3a5e" for i in range(10)]
    fig = go.Figure(go.Bar(
        x=list(range(10)), y=probs,
        marker_color=colors,
        text=[f"{p:.1f}%" for p in probs],
        textposition="outside",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c0c0e0"), height=260,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(tickvals=list(range(10)), gridcolor="#2a2a3e"),
        yaxis=dict(range=[0, 115], gridcolor="#2a2a3e"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # XAI heatmaps
    if st.session_state.get("xai_on"):
        gc   = st.session_state.get("gradcam_path")
        lime = st.session_state.get("lime_path")
        if gc or lime:
            st.markdown('<div class="section-title">🔥 XAI Heatmaps</div>', unsafe_allow_html=True)
            xai_cols = st.columns(2)
            # Heatmaps are written to frontend/static/heatmaps/ but the stored
            # path is relative as "static/heatmaps/..." — prepend frontend/.
            gc_full   = ROOT / "frontend" / gc   if gc   else None
            lime_full = ROOT / "frontend" / lime if lime else None
            
            if gc_full and gc_full.exists():
                with xai_cols[0]:
                    st.image(str(gc_full), caption="Grad-CAM", use_container_width=True)
            elif gc_full:
                with xai_cols[0]:
                    st.warning(f"Grad-CAM image not found")
                    
            if lime_full and lime_full.exists():
                with xai_cols[1]:
                    st.image(str(lime_full), caption="LIME", use_container_width=True)
            elif lime_full:
                with xai_cols[1]:
                    st.warning(f"LIME image not found")

    # Feedback
    st.markdown('<div class="section-title">Was this correct?</div>', unsafe_allow_html=True)
    fb_cols = st.columns([1, 1, 2])
    with fb_cols[0]:
        if st.button("✅ Yes", use_container_width=True):
            _submit_feedback(True, None)
            st.success("Feedback saved!")
    with fb_cols[1]:
        true_lbl = st.number_input("Correct digit", 0, 9, step=1, label_visibility="collapsed",
                                   key="true_lbl")
    with fb_cols[2]:
        if st.button("❌ No – submit correction", use_container_width=True):
            _submit_feedback(False, int(true_lbl))
            st.success("Feedback saved!")


def _save_prediction(result, image_arr, input_type, xai_on):
    try:
        SessionLocal = load_db()
        from backend.database.models import PredictionLog
        import cv2
        db = SessionLocal()

        # Save image
        img_path = None
        uploads_dir = ROOT / "frontend" / "static" / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        fname = f"upload_{uuid.uuid4().hex[:10]}.png"
        img_bgr = image_arr if image_arr.ndim == 3 else cv2.cvtColor(image_arr, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(str(uploads_dir / fname), img_bgr)
        img_path = f"static/uploads/{fname}"

        log = PredictionLog(
            session_id        = st.session_state.get("session_id", uuid.uuid4().hex),
            input_type        = input_type,
            image_path        = img_path,
            model_used        = result["model_used"],
            predicted_digit   = result["predicted_digit"],
            confidence        = result["confidence"],
            top3_predictions  = result.get("top3_predictions"),
            all_probabilities = result.get("all_probabilities"),
            gradcam_path      = st.session_state.get("gradcam_path") if xai_on else None,
            saliency_path     = None,
            processing_time_ms= result.get("processing_time_ms"),
        )
        db.add(log)
        db.commit()
        st.session_state["last_log_id"] = log.id
        db.close()
    except Exception as e:
        pass  # DB logging is non-fatal


def _submit_feedback(is_correct, true_label):
    try:
        SessionLocal = load_db()
        from backend.database.models import PredictionLog
        log_id = st.session_state.get("last_log_id")
        if not log_id:
            return
        db = SessionLocal()
        record = db.query(PredictionLog).filter(PredictionLog.id == log_id).first()
        if record:
            record.is_correct  = is_correct
            record.true_label  = true_label
            db.commit()
        db.close()
    except Exception:
        pass


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════
def page_dashboard():
    st.markdown("## 📊 Analytics Dashboard")

    # ── KPI cards from DB ─────────────────────────────────────────────────────
    try:
        SessionLocal = load_db()
        from backend.database.models import PredictionLog
        from sqlalchemy import func as sqlfunc
        db = SessionLocal()
        total        = db.query(sqlfunc.count(PredictionLog.id)).scalar() or 0
        avg_conf     = db.query(sqlfunc.avg(PredictionLog.confidence)).scalar() or 0
        avg_ms       = db.query(sqlfunc.avg(PredictionLog.processing_time_ms)).scalar() or 0
        # Most predicted digit
        most_digit_row = (
            db.query(PredictionLog.predicted_digit, sqlfunc.count(PredictionLog.id).label("cnt"))
            .group_by(PredictionLog.predicted_digit)
            .order_by(sqlfunc.count(PredictionLog.id).desc())
            .first()
        )
        most_digit = most_digit_row[0] if most_digit_row else "–"
        db.close()
    except Exception:
        total = avg_conf = avg_ms = 0
        most_digit = "–"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🧠 Total Predictions", f"{total:,}")
    k2.metric("🎯 Avg Confidence",     f"{avg_conf:.1f}%")
    k3.metric("⚡ Avg Response",        f"{avg_ms:.1f} ms")
    k4.metric("⭐ Most Predicted",      str(most_digit))

    st.divider()

    # ── Runtime charts from DB ────────────────────────────────────────────────
    try:
        SessionLocal = load_db()
        from backend.database.models import PredictionLog
        db = SessionLocal()
        rows = db.query(PredictionLog).all()
        db.close()
        df_hist = pd.DataFrame([{
            "predicted_digit":    r.predicted_digit,
            "confidence":         r.confidence,
            "model_used":         r.model_used,
            "input_type":         r.input_type,
            "processing_time_ms": r.processing_time_ms,
            "created_at":         r.created_at,
        } for r in rows])
    except Exception:
        df_hist = pd.DataFrame()

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">Digit Distribution</div>', unsafe_allow_html=True)
        if not df_hist.empty:
            dist = df_hist["predicted_digit"].value_counts().sort_index().reset_index()
            dist.columns = ["Digit", "Count"]
            fig = px.bar(dist, x="Digit", y="Count",
                         color="Count", color_continuous_scale="Viridis",
                         text="Count")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#c0c0e0", height=280, margin=dict(t=10,b=0,l=0,r=0),
                               xaxis=dict(tickvals=list(range(10)), gridcolor="#2a2a3e"),
                               yaxis=dict(gridcolor="#2a2a3e"), coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No prediction history yet.")

    with col_b:
        st.markdown('<div class="section-title">Confidence Histogram</div>', unsafe_allow_html=True)
        if not df_hist.empty:
            fig = px.histogram(df_hist, x="confidence", nbins=20,
                               color_discrete_sequence=["#4a9eff"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#c0c0e0", height=280, margin=dict(t=10,b=0,l=0,r=0),
                               xaxis=dict(gridcolor="#2a2a3e"), yaxis=dict(gridcolor="#2a2a3e"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No prediction history yet.")

    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown('<div class="section-title">Model Usage Comparison</div>', unsafe_allow_html=True)
        if not df_hist.empty and "model_used" in df_hist.columns:
            mc = df_hist["model_used"].value_counts().reset_index()
            mc.columns = ["Model", "Count"]
            fig = px.bar(mc, x="Model", y="Count", color="Model", text="Count")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#c0c0e0", height=280, margin=dict(t=10,b=0,l=0,r=0),
                               showlegend=False, xaxis=dict(gridcolor="#2a2a3e"),
                               yaxis=dict(gridcolor="#2a2a3e"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No prediction history yet.")

    with col_d:
        st.markdown('<div class="section-title">Input Type Split</div>', unsafe_allow_html=True)
        if not df_hist.empty and "input_type" in df_hist.columns:
            it = df_hist["input_type"].value_counts().reset_index()
            it.columns = ["Type", "Count"]
            fig = px.pie(it, names="Type", values="Count",
                         color_discrete_sequence=["#4a9eff", "#a78bfa"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c0c0e0",
                               height=280, margin=dict(t=10,b=0,l=40,r=40))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No prediction history yet.")

    st.divider()

    # ── Model training metrics comparison ────────────────────────────────────
    st.markdown('<div class="section-title">📈 Trained Model Accuracy Comparison</div>', unsafe_allow_html=True)

    metric_rows = []
    seen_models = set()
    # Sort so that files without optimizer suffix (e.g. mobilenetv2) come first,
    # then optimizer-suffixed ones; deduplicate keeping best accuracy per base name.
    all_metric_files = sorted(p for p in MODELS_DIR.glob("*_metrics.json") if not p.name.endswith("_full_metrics.json"))
    for p in all_metric_files:
        try:
            data = json.loads(p.read_text())
            model_name = data.get("model", p.stem.replace("_metrics", ""))

            # Raw accuracy value may be fraction (0.995) or percent (99.5) — normalise to %
            raw_acc = data.get("accuracy", data.get("test_accuracy", 0)) or 0
            acc_pct = round(raw_acc * 100, 2) if raw_acc <= 1.0 else round(raw_acc, 2)

            raw_f1  = data.get("macro_f1", 0) or 0
            f1_pct  = round(raw_f1 * 100, 2) if raw_f1 <= 1.0 else round(raw_f1, 2)

            raw_auc = data.get("auc_roc", 0) or 0
            auc_pct = round(raw_auc * 100, 2) if raw_auc <= 1.0 else round(raw_auc, 2)

            params  = data.get("parameters", 0) or 0

            # Keep highest accuracy entry if the same model name appears twice
            if model_name in seen_models:
                existing = next(r for r in metric_rows if r["Model"] == model_name)
                if acc_pct > existing["Accuracy"]:
                    metric_rows.remove(existing)
                else:
                    continue

            seen_models.add(model_name)
            metric_rows.append({
                "Model":    model_name,
                "Accuracy": acc_pct,
                "Macro F1": f1_pct,
                "AUC-ROC":  auc_pct,
                "Params":   params,
            })
        except Exception:
            pass

    if metric_rows:
        df_m = pd.DataFrame(metric_rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)

        # Bar chart – wider to fit all 10 models
        fig = px.bar(
            df_m, x="Model", y="Accuracy", color="Accuracy",
            color_continuous_scale="RdYlGn",
            range_y=[max(80, df_m["Accuracy"].min() - 2), 100.5],
            text=df_m["Accuracy"].apply(lambda v: f"{v:.2f}%"),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c0c0e0", height=400,
            margin=dict(t=30, b=80, l=0, r=0),
            xaxis=dict(gridcolor="#2a2a3e", tickangle=-35),
            yaxis=dict(gridcolor="#2a2a3e"),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Sortable summary table
        try:
            st.dataframe(
                df_m.style.background_gradient(subset=["Accuracy"], cmap="RdYlGn"),
                use_container_width=True, hide_index=True,
            )
        except Exception:
            st.dataframe(df_m, use_container_width=True, hide_index=True)

        # Export
        st.download_button("⬇️ Download CSV", df_m.to_csv(index=False),
                           "model_metrics.csv", "text/csv")
    else:
        st.info("No model metrics files found in models/")

    st.divider()

    # ── Training curve plots ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">Training Curves & Evaluation Plots</div>', unsafe_allow_html=True)
    plots_dir = ROOT / "frontend" / "static" / "plots"

    # Explicit curated list: small/medium/deep × adam/nadam/rmsprop (9 combos)
    CURATED_MODELS = [
        "cnn_small_adam",   "cnn_small_nadam",   "cnn_small_rmsprop",
        "cnn_medium_adam",  "cnn_medium_nadam",  "cnn_medium_rmsprop",
        "cnn_deep_adam",    "cnn_deep_nadam",    "cnn_deep_rmsprop",
    ]
    available_plot_models = CURATED_MODELS if plots_dir.exists() else []

    if available_plot_models:
        sel = st.selectbox("Select model", available_plot_models)

        def _find_plot(stem, *suffixes):
            """Return path of first existing variant, else None.
            Also tries the base model name (without optimizer suffix) as fallback."""
            base = "_".join(stem.split("_")[:2])  # e.g. cnn_deep_adam → cnn_deep
            candidates = [stem] + ([base] if base != stem else [])
            for s in suffixes:
                for c in candidates:
                    p = plots_dir / f"{c}{s}"
                    if p.exists():
                        return p
            return None

        # Each entry: (label, path-or-None)
        plot_slots = [
            ("Training Curves",        _find_plot(sel, "_training_curves.png")),
            ("Confusion Matrix",        _find_plot(sel, "_confusion_matrix.png", "_cm.png")),
            ("Normalised CM",           _find_plot(sel, "_cm_norm.png")),
            ("ROC Curve",               _find_plot(sel, "_roc.png")),
            ("PR Curve",                _find_plot(sel, "_pr_curve.png")),
            ("Per-Class Metrics",       _find_plot(sel, "_per_class.png")),
        ]
        # Only keep slots where the file was found
        found = [(lbl, p) for lbl, p in plot_slots if p is not None]

        if found:
            # Show in a 2-column grid
            for i in range(0, len(found), 2):
                cols = st.columns(2)
                for j, (lbl, img_path) in enumerate(found[i:i+2]):
                    with cols[j]:
                        st.image(str(img_path), caption=lbl, use_container_width=True)
        else:
            st.info(f"No plot images found for **{sel}**.")
    else:
        st.info("No training plot images found. Run training first.")

    st.divider()

    # ── Runtime Logs ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">📋 Runtime Logs</div>', unsafe_allow_html=True)

    import re as _re

    logs_dir = ROOT / "logs"
    _LOG_RE = _re.compile(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+\s+\|\s+(\w+)\s+\|\s+(.+)$"
    )

    log_entries = []
    if logs_dir.exists():
        # Read run_all.log first, then any model-specific log files
        log_files = [logs_dir / "run_all.log"] + [
            p for p in sorted(logs_dir.iterdir())
            if p.is_file() and p.name != "run_all.log" and p.suffix == ".log"
        ]
        for lf in log_files:
            if not lf.exists():
                continue
            source = lf.stem
            try:
                lines = lf.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines:
                    m = _LOG_RE.match(line.strip())
                    if m:
                        log_entries.append({
                            "Time":    m.group(1),
                            "Level":   m.group(2),
                            "Source":  source,
                            "Message": m.group(3).strip(),
                        })
            except Exception:
                pass

    if log_entries:
        df_logs = pd.DataFrame(log_entries)
        # Most recent first
        df_logs = df_logs.iloc[::-1].reset_index(drop=True).head(500)

        lf_col, ls_col = st.columns([2, 2])
        with lf_col:
            level_filter = st.selectbox(
                "Level", ["ALL", "INFO", "WARNING", "ERROR"],
                label_visibility="collapsed", key="log_level"
            )
        with ls_col:
            source_opts = ["ALL"] + sorted(df_logs["Source"].unique().tolist())
            source_filter = st.selectbox(
                "Source", source_opts,
                label_visibility="collapsed", key="log_source"
            )

        filtered = df_logs.copy()
        if level_filter != "ALL":
            filtered = filtered[filtered["Level"] == level_filter]
        if source_filter != "ALL":
            filtered = filtered[filtered["Source"] == source_filter]

        def _colour_level(val):
            if val == "ERROR":   return "background-color:#3a0d0d; color:#f87171"
            if val == "WARNING": return "background-color:#3a2e00; color:#fbbf24"
            return "background-color:#0d1f0d; color:#4ade80"

        try:
            st.dataframe(
                filtered.style.applymap(_colour_level, subset=["Level"]),
                use_container_width=True, hide_index=True, height=320,
            )
        except Exception:
            st.dataframe(filtered, use_container_width=True, hide_index=True, height=320)
        st.caption(f"Showing {len(filtered):,} of {len(df_logs):,} log entries from {logs_dir}")
        st.download_button(
            "⬇️ Export Logs CSV",
            filtered.to_csv(index=False),
            "runtime_logs.csv", "text/csv",
        )
    else:
        st.info("No log files found in logs/ directory.")

    st.divider()

    # ── Audit Reports Export (Live) ────────────────────────────────────────────
    st.markdown('<div class="section-title">📂 Audit Reports Export</div>', unsafe_allow_html=True)
    st.caption("Generate a fresh report from the current database — includes all predictions up to this moment.")

    try:
        from backend.database.db import SessionLocal as _SL
        from backend.database.models import PredictionLog as _PL
        from backend.services.report_service import generate_pdf_report, generate_csv, generate_excel
        import datetime as _dt

        # Build records + summary once (shared by all 3 buttons)
        @st.cache_data(ttl=30, show_spinner=False)
        def _live_report_data():
            db = _SL()
            try:
                recs_orm = db.query(_PL).order_by(_PL.created_at.desc()).all()
                records = [{
                    "id":                 r.id,
                    "session_id":         r.session_id,
                    "input_type":         r.input_type,
                    "model_used":         r.model_used,
                    "predicted_digit":    r.predicted_digit,
                    "confidence":         r.confidence,
                    "processing_time_ms": r.processing_time_ms,
                    "is_correct":         r.is_correct,
                    "true_label":         r.true_label,
                    "created_at":         str(r.created_at),
                } for r in recs_orm]
            finally:
                db.close()

            total = len(records)
            avg_c = sum(r["confidence"] or 0 for r in records) / max(total, 1)
            avg_t = sum(r["processing_time_ms"] or 0 for r in records) / max(total, 1)
            digit_counts = {}
            for r in records:
                d = r["predicted_digit"]
                digit_counts[d] = digit_counts.get(d, 0) + 1
            summary = {
                "total":             total,
                "avg_confidence":    round(avg_c, 2),
                "avg_time_ms":       round(avg_t, 2),
                "canvas_count":      sum(1 for r in records if r["input_type"] == "canvas"),
                "upload_count":      sum(1 for r in records if r["input_type"] == "upload"),
                "most_common_digit": max(digit_counts, key=digit_counts.get) if digit_counts else None,
            }
            return records, summary

        records, summary = _live_report_data()
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")

        st.info(f"📊 **{summary['total']} predictions** in database  •  "
                f"Avg confidence: **{summary['avg_confidence']:.1f}%**  •  "
                f"Avg response: **{summary['avg_time_ms']:.1f} ms**")

        rc1, rc2, rc3 = st.columns(3)

        with rc1:
            with st.spinner("Building PDF…"):
                pdf_bytes = generate_pdf_report(records, summary)
            st.download_button(
                "📄 Download PDF Report",
                pdf_bytes,
                f"report_{stamp}.pdf",
                "application/pdf",
                use_container_width=True,
            )

        with rc2:
            with st.spinner("Building CSV…"):
                csv_bytes = generate_csv(records)
            st.download_button(
                "📊 Download CSV Report",
                csv_bytes,
                f"predictions_{stamp}.csv",
                "text/csv",
                use_container_width=True,
            )

        with rc3:
            with st.spinner("Building Excel…"):
                xlsx_bytes = generate_excel(records)
            st.download_button(
                "📗 Download Excel Report",
                xlsx_bytes,
                f"predictions_{stamp}.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    except Exception as e:
        st.error(f"Report generation failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
def _history_to_pdf(df: pd.DataFrame, model_filter: str, digit_filter: str) -> bytes:
    """Generate a PDF table of prediction history rows using ReportLab."""
    from io import BytesIO
    from reportlab.lib.pagesizes import landscape, A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    import datetime

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=landscape(A4),
        leftMargin=1*cm, rightMargin=1*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm,
    )
    styles = getSampleStyleSheet()
    elements = []

    # Title
    title = Paragraph(
        "<b>Prediction History Report</b>",
        styles["Title"],
    )
    elements.append(title)

    # Subtitle / filters
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    subtitle = Paragraph(
        f"Generated: {now} &nbsp;|&nbsp; Model: {model_filter} &nbsp;|&nbsp; Digit: {digit_filter} &nbsp;|&nbsp; Records: {len(df)}",
        styles["Normal"],
    )
    elements.append(subtitle)
    elements.append(Spacer(1, 0.4*cm))

    # Table data
    col_widths = [1.2*cm, 1.4*cm, 2*cm, 5*cm, 3.5*cm, 2*cm, 2.4*cm, 1.8*cm, 3.8*cm]
    header = list(df.columns)
    data   = [header] + df.astype(str).values.tolist()

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        # Header
        ("BACKGROUND",   (0, 0), (-1, 0),  colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",     (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, 0),  8),
        ("ALIGN",        (0, 0), (-1, 0),  "CENTER"),
        # Body
        ("FONTNAME",     (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",     (0, 1), (-1, -1), 7.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EFF6FF")]),
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
    ]))
    elements.append(tbl)
    doc.build(elements)
    return buf.getvalue()


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: HISTORY
# ═════════════════════════════════════════════════════════════════════════════
def page_history():
    st.markdown("## 🕐 Prediction History")

    # ── Filters ───────────────────────────────────────────────────────────────
    f1, f2, f3 = st.columns([2, 2, 1])
    with f1:
        model_filter = st.selectbox("Filter by model", ["All Models"] + AVAILABLE_MODELS)
    with f2:
        digit_filter = st.selectbox("Filter by digit", ["All Digits"] + [str(i) for i in range(10)])
    with f3:
        per_page = st.selectbox("Rows / page", [10, 20, 50], index=1)

    try:
        SessionLocal = load_db()
        from backend.database.models import PredictionLog
        db = SessionLocal()
        query = db.query(PredictionLog)
        if model_filter != "All Models":
            query = query.filter(PredictionLog.model_used == model_filter)
        if digit_filter != "All Digits":
            query = query.filter(PredictionLog.predicted_digit == int(digit_filter))

        total_records = query.count()
        total_pages   = max(1, (total_records + per_page - 1) // per_page)

        # Pagination
        if "hist_page" not in st.session_state:
            st.session_state["hist_page"] = 1
        page = st.session_state["hist_page"]
        page = max(1, min(page, total_pages))

        records = (
            query.order_by(PredictionLog.id.desc())
            .offset((page - 1) * per_page)
            .limit(per_page)
            .all()
        )
        db.close()

        # Build display DataFrame
        import datetime as _dt
        _IST = _dt.timezone(_dt.timedelta(hours=5, minutes=30))

        def _to_ist(ts):
            if ts is None:
                return ""
            if isinstance(ts, str):
                try:
                    ts = _dt.datetime.fromisoformat(ts)
                except Exception:
                    return ts[:16]
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=_dt.timezone.utc)
            return ts.astimezone(_IST).strftime("%Y-%m-%d %H:%M")

        rows = []
        for r in records:
            top3_str = " | ".join(
                f"{t['digit']}:{t['confidence']:.1f}%"
                for t in (r.top3_predictions or [])[:3]
            )
            rows.append({
                "ID":        r.id,
                "Digit":     r.predicted_digit,
                "Conf %":    round(r.confidence, 1) if r.confidence else 0,
                "Top-3":     top3_str,
                "Model":     r.model_used,
                "Type":      r.input_type,
                "Time (ms)": round(r.processing_time_ms, 1) if r.processing_time_ms else None,
                "Correct":   ("✅" if r.is_correct else "❌" if r.is_correct is False else "—"),
                "Date":      _to_ist(r.created_at),
            })

        if rows:
            df_show = pd.DataFrame(rows)

            # Colour-code confidence
            def colour_conf(val):
                if val >= 90:  return "background-color:#0d3a1a; color:#4ade80"
                if val >= 70:  return "background-color:#3a2e00; color:#fbbf24"
                return "background-color:#3a0d0d; color:#f87171"

            try:
                st.dataframe(
                    df_show.style.applymap(colour_conf, subset=["Conf %"]),
                    use_container_width=True, hide_index=True, height=420,
                )
            except Exception:
                st.dataframe(df_show, use_container_width=True, hide_index=True, height=420)

            # Pagination controls
            p_cols = st.columns([1, 3, 1])
            with p_cols[0]:
                if st.button("◀ Prev", disabled=(page <= 1)):
                    st.session_state["hist_page"] = page - 1
                    st.rerun()
            with p_cols[1]:
                st.markdown(
                    f"<p style='text-align:center;color:#7070a0;margin-top:0.4rem'>"
                    f"Page {page} of {total_pages}  |  {total_records} records total</p>",
                    unsafe_allow_html=True,
                )
            with p_cols[2]:
                if st.button("Next ▶", disabled=(page >= total_pages)):
                    st.session_state["hist_page"] = page + 1
                    st.rerun()

            # Export — CSV + PDF side by side
            full_df = pd.DataFrame(rows)
            stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            exp_c1, exp_c2 = st.columns(2)
            with exp_c1:
                st.download_button(
                    "⬇️ Download CSV",
                    full_df.to_csv(index=False),
                    f"History_{stamp}.csv", "text/csv", use_container_width=True
                )
            with exp_c2:
                pdf_bytes = _history_to_pdf(full_df, model_filter, digit_filter)
                st.download_button(
                    "📄 Download PDF",
                    pdf_bytes,
                    f"History_{stamp}.pdf", "application/pdf", use_container_width=True
                )
        else:
            st.info("No records found for the selected filters.")

    except Exception as e:
        st.error(f"Failed to load history: {e}")
# ═════════════════════════════════════════════════════════════════════════════
# PAGE: ADVERSARIAL FGSM
# ═════════════════════════════════════════════════════════════════════════════
def page_adversarial():
    st.markdown("## 🛡️ Adversarial Attack Explorer (FGSM)")
    st.markdown("Use the **Fast Gradient Sign Method (FGSM)** to add calculated noise to an image and fool the model.")

    base_image = st.session_state.get("last_image")
    selected_model = st.session_state.get("last_model", "cnn_medium")

    if base_image is None:
        st.info("💡 Go to the **Predict** tab first, draw or upload a digit and run a prediction, then return here.")

    col_ctrl, col_viz = st.columns([1, 2])
    with col_ctrl:
        st.markdown('<div class="section-title">Attack Parameters</div>', unsafe_allow_html=True)
        adv_model = st.selectbox(
            "Model to attack",
            options=AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(selected_model) if selected_model in AVAILABLE_MODELS else 0,
            format_func=lambda m: MODEL_LABELS.get(m, m),
        )
        epsilon = st.slider(
            "Noise Strength (Epsilon)",
            min_value=0.01, max_value=0.50, value=0.10, step=0.01,
            help="Higher epsilon = more noise = higher chance of fooling the model."
        )
        attack_btn = st.button(
            "🧨 Generate Attack", type="primary", use_container_width=True,
            disabled=(base_image is None)
        )
        if attack_btn and base_image is not None:
            with st.spinner("Running FGSM attack…"):
                try:
                    _, _, _, fgsm_fn, _ = load_prediction_service()
                    attack_result = fgsm_fn(base_image, epsilon, adv_model)
                    if attack_result is None:
                        st.error("❌ Attack failed — model not available. Check models/ directory.")
                        st.session_state.pop("fgsm_result", None)
                    else:
                        st.session_state["fgsm_result"] = attack_result
                except Exception as exc:
                    st.error(f"❌ Attack error: {exc}")
                    st.session_state.pop("fgsm_result", None)

    with col_viz:
        st.markdown('<div class="section-title">Results</div>', unsafe_allow_html=True)
        result = st.session_state.get("fgsm_result")

        if base_image is None:
            st.info("👈 Go to **Predict** tab, run a prediction, then come back here.")
        elif result:
            c1, c2 = st.columns(2)
            with c1:
                st.image(base_image, caption=f"Original → Predicted: {result['original_digit']}",
                         use_container_width=True, clamp=True)
            with c2:
                adv_img_path = ROOT / "frontend" / result["adversarial_image_path"]
                if adv_img_path.exists():
                    conf_str = f"{result['confidence']:.1f}%" if result.get("confidence") is not None else "N/A"
                    st.image(str(adv_img_path),
                             caption=f"Perturbed → Predicted: {result['predicted_digit']} @ {conf_str}",
                             use_container_width=True)
                else:
                    st.warning("Adversarial image not found on disk.")
            st.divider()
            if result["original_digit"] != result["predicted_digit"]:
                st.success(f"🎉 Model **fooled**! Predicted **{result['predicted_digit']}** instead of **{result['original_digit']}**.")
            else:
                st.warning(f"🛡️ Model stayed **robust** — still predicted **{result['original_digit']}**. Try a higher epsilon.")
        else:
            st.info("Click **Generate Attack** to see the results.")
            
    st.divider()
    st.markdown("### Robustness Defense")
    st.info("To defend against these attacks, we can use **Adversarial Training**. A robust model is trained on both clean and adversarial images, or uses a noise-filtering layer. Once trained, select the `_adversarial` model from the Predict tab to see if it resists the attack better!")
    
    col_def1, col_def2 = st.columns([1, 2])
    with col_def1:
        def_model = st.selectbox(
            "Base model to train",
            options=AVAILABLE_MODELS,
            format_func=lambda m: MODEL_LABELS.get(m, m),
            key="def_model"
        )
        train_btn = st.button("🛡️ Run Adversarial Training", type="primary", use_container_width=True)
        if train_btn:
            with st.spinner(f"Training robust {def_model}... This will take a few moments."):
                try:
                    from adversarial.defenses import adversarial_training
                    # Run training with 3 epochs
                    res = adversarial_training(base_model_name=def_model, epochs=3, batch_size=128)
                    if res:
                        st.success(f"🎉 Successfully trained **{def_model}_adversarial**! Refresh the page and go to the Predict tab to try it out.")
                    else:
                        st.error("❌ Failed to train model.")
                except Exception as e:
                    st.error(f"❌ Error during training: {e}")
# ═════════════════════════════════════════════════════════════════════════════
# MAIN – Navigation
# ═════════════════════════════════════════════════════════════════════════════
def main():
    # Initialise session state
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex

    # ── Top navbar ────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="
        background: linear-gradient(90deg,#0f0f1a 0%,#1a1a2e 100%);
        padding: 0.7rem 1.5rem;
        margin: -1rem -1rem 1rem -1rem;
        border-bottom: 1px solid #2a2a4e;
        display: flex; align-items: center; gap: 1rem;
    ">
      <span style="font-size:1.5rem">🧠</span>
      <span style="font-weight:700;font-size:1.2rem;color:#e0e0ff;letter-spacing:0.5px">DigitAI</span>
      <span style="color:#4a4a6a;font-size:0.9rem;margin-left:0.5rem">Advanced Digit Recognition</span>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["✏️  Predict", "📊  Dashboard", "🕐  History", "🛡️  Adversarial"])
    with tab1:
        page_predict()
    with tab2:
        page_dashboard()
    with tab3:
        page_history()
    with tab4:
        page_adversarial()


if __name__ == "__main__":
    main()
