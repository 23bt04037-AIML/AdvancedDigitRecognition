# Advanced Handwritten Digit Recognition Using Deep Learning (CNN)

A production-ready, full-stack deep learning application for handwritten digit recognition with explainable AI, adversarial robustness testing, and comprehensive analytics.

---

## Architecture

```
Frontend (HTML5/Bootstrap/JS)
        │
        ▼
FastAPI REST API  (backend/)
        │
        ▼
AI Inference Layer
├── CNN Small / Medium / Deep
├── MobileNetV2 (Transfer Learning)
└── ResNet50    (Transfer Learning)
        │
  ┌─────┼──────┐
  ▼     ▼      ▼
GradCAM LIME Saliency (XAI)
        │
        ▼
MySQL Database  (SQLAlchemy ORM)
        │
        ▼
Dashboard / PDF / CSV / Excel Reports
```

---

## Quick Start

### 1. Prerequisites
- Python 3.11+
- MySQL 8.x (or Docker)
- 4 GB RAM minimum

### 2. Clone & Install
```bash
git clone https://github.com/youruser/AdvancedDigitRecognition.git
cd AdvancedDigitRecognition
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment
```bash
cp .env.example .env
# Edit .env with your MySQL credentials
```

### 4. Train models
```bash
# Train all CNN architectures (≈ 30–60 min depending on hardware)
python -m training.train

# Or train a single model
python -m training.train --model cnn_medium --epochs 25 --optimizer adam

# Transfer learning (MobileNetV2 + ResNet50)
python -m training.transfer_learning --model both

# Optimizer comparison experiments
python -m training.optimizer_experiments
```

### 5. Start the API server
```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** in your browser.

---

## Docker Deployment

```bash
cd deployment

# Build and start all services (app + MySQL + Nginx)
docker compose up -d --build

# View logs
docker compose logs -f app

# Stop
docker compose down
```

App will be available at **http://localhost** (port 80 via Nginx).

---

## Project Structure

```
AdvancedDigitRecognition/
├── backend/
│   ├── app.py                  # FastAPI entry point
│   ├── database/
│   │   ├── db.py               # SQLAlchemy engine & session
│   │   └── models.py           # ORM models
│   ├── routes/
│   │   ├── predict.py          # Prediction endpoints
│   │   └── dashboard.py        # Dashboard & export endpoints
│   └── services/
│       ├── prediction_service.py  # Inference + Grad-CAM + Saliency
│       └── report_service.py      # PDF / CSV / Excel
├── training/
│   ├── train.py                # Multi-model training pipeline
│   ├── optimizer_experiments.py
│   └── transfer_learning.py    # MobileNetV2 + ResNet50
├── preprocessing/
│   └── preprocess.py           # Image pipeline + augmentation
├── explainability/
│   ├── gradcam.py
│   ├── lime_explainer.py
│   └── saliency_maps.py
├── adversarial/
│   ├── fgsm_attack.py          # FGSM attack + robustness eval
│   └── defenses.py             # Adversarial training + distillation
├── evaluation/
│   ├── metrics.py              # All metrics + plots
│   └── cross_validation.py     # Stratified K-Fold CV
├── dashboard/
│   └── charts.py               # Chart data builders
├── reporting/
│   └── report_generator.py     # Report orchestration
├── frontend/
│   ├── templates/
│   │   ├── index.html          # Draw/Upload + predict UI
│   │   ├── dashboard.html      # Analytics dashboard
│   │   └── history.html        # Paginated prediction log
│   └── static/
│       ├── css/style.css
│       ├── js/canvas.js
│       └── js/dashboard.js
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── nginx.conf
│   └── init.sql
├── tests/
│   └── test_api.py
├── .github/
│   └── workflows/deploy.yml    # CI/CD pipeline
└── requirements.txt
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict/canvas` | Predict from base64 canvas image |
| POST | `/api/predict/upload` | Predict from uploaded file |
| POST | `/api/predict/feedback` | Submit user feedback / correction |
| GET  | `/api/predict/history` | Paginated prediction log |
| GET  | `/api/predict/models` | List available trained models |
| GET  | `/api/dashboard/summary` | KPI summary |
| GET  | `/api/dashboard/digit-distribution` | Per-digit counts |
| GET  | `/api/dashboard/confidence-histogram` | Confidence buckets |
| GET  | `/api/dashboard/model-comparison` | Model usage stats |
| GET  | `/api/dashboard/runtime-logs` | Application runtime logs |
| GET  | `/api/dashboard/export/csv` | Download predictions CSV |
| GET  | `/api/dashboard/export/excel` | Download predictions Excel |
| GET  | `/api/dashboard/export/pdf` | Download PDF report |
| GET  | `/docs` | Interactive Swagger UI |
| GET  | `/health` | Health check |

---

## Features

### AI Models
| Model | Params | Expected Acc |
|-------|--------|-------------|
| CNN Small | ~180K | ~99.1% |
| CNN Medium | ~850K | ~99.4% |
| CNN Deep | ~2.1M | ~99.5% |
| MobileNetV2 | ~2.3M | ~99.3% |
| ResNet50 | ~23M | ~99.2% |

### Explainable AI (XAI)
- **Grad-CAM** – gradient-weighted class activation maps
- **LIME** – local surrogate model explanations
- **Vanilla Saliency** – input gradient visualisation
- **Integrated Gradients** – path-integrated attribution
- **Feature Activation Maps** – intermediate layer activations

### Adversarial Robustness
- **FGSM Attack** – Fast Gradient Sign Method
- **Adversarial Training** – fine-tuning on mixed clean+adversarial data
- **Input Defenses** – Gaussian smoothing, median filter, feature squeezing
- **Defensive Distillation** – soft-label knowledge distillation

### Reporting
- PDF report with summary stats + confusion matrices
- CSV export of all prediction logs
- Excel export with auto-sized columns
- Audit trail for all predictions

---

## Running Tests

```bash
pytest tests/ -v --tb=short
```

---

## CI/CD

The GitHub Actions pipeline (`.github/workflows/deploy.yml`) runs:
1. **Test** – pytest with a live MySQL service container
2. **Build** – Docker image pushed to GitHub Container Registry
3. **Deploy** – SSH deploy to production server (on push to `main`)

Required GitHub Secrets:
- `DEPLOY_HOST` – production server IP/hostname
- `DEPLOY_USER` – SSH username
- `DEPLOY_KEY`  – SSH private key

---

## Technologies Used

| Layer | Technology |
|-------|-----------|
| Frontend | HTML5, CSS3, Bootstrap 5, Chart.js, Font Awesome |
| Drawing Canvas | HTML5 Canvas API |
| Backend API | FastAPI + Uvicorn |
| Deep Learning | TensorFlow 2.15 / Keras |
| Transfer Learning | MobileNetV2, ResNet50 |
| NAS / HPO | KerasTuner |
| Explainability | Grad-CAM, LIME, Saliency Maps |
| Database | MySQL 8 + SQLAlchemy 2.0 |
| Reporting | ReportLab (PDF), openpyxl (Excel), pandas (CSV) |
| Containerisation | Docker + Docker Compose + Nginx |
| CI/CD | GitHub Actions |
| Testing | pytest + httpx |
