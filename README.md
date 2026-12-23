# Brain MRI Review Assistant

**Mars Shot X AI Hackathon** · Research & Radiologist Assistance Prototype

An AI-assisted web application built with an **Angular frontend** and a **Python (FastAPI) backend** to help radiologists review brain MRI slices, flag potentially abnormal slices once a trained ML model is connected, and generate a short, objective structured review summary.

> **Disclaimer:** This application is for **research, educational, and radiologist-assistance purposes only**. It does **not** diagnose diseases, rule out pathology, or replace qualified medical professionals.

---

## Key Integrity Principles

- **No fake AI predictions:** Predictions are withheld until a real trained model is installed in `backend/models/`.
- **No random confidence scores:** Scores are displayed only when produced by the model, and explicitly labeled **calibrated** or **uncalibrated**.
- **No assumed class labels:** Exact class labels come solely from `backend/models/model_config.json`.
- **No fake dashboard statistics:** Counts reflect actual uploaded and analyzed MRI records stored in `backend/data/scans.json`.
- **No invented evaluation metrics:** The Evaluation Dashboard reads only `backend/models/evaluation_results.json`.

---

## Architecture & Project Structure

```text
MRI-SCAN/
├── README.md
├── backend/                        # Python FastAPI backend
│   ├── app.py                      # REST API server (CORS, uploads, analysis, exports)
│   ├── predict.py                  # ML model loader & inference interface
│   ├── summary.py                  # Objective structured review summary generator
│   ├── storage.py                  # JSON scan history, real stats & evaluation loader
│   ├── requirements.txt            # Python dependencies
│   ├── src/
│   │   ├── __init__.py
│   │   └── preprocessing.py        # Validation, metadata extraction & configurable preprocessing
│   ├── models/                     # Drop trained model + config + evaluation JSON here
│   │   ├── README.md
│   │   ├── model_config.example.json
│   │   └── evaluation_results.example.json
│   ├── data/                       # Created automatically (stores real scan history)
│   └── assets/                     # Created automatically (sanitized PNG previews)
│
└── frontend/                       # Angular medical dashboard UI
    ├── angular.json
    ├── package.json
    ├── tsconfig.json
    └── src/
        ├── index.html
        ├── main.ts
        ├── styles.css              # Dark blue & white medical theme + subtle animations
        └── app/
            ├── app.config.ts
            ├── app.routes.ts
            ├── app.component.*     # Sidebar layout + disclaimer banner + navigation
            ├── models/
            │   └── api.models.ts   # TypeScript interfaces matching FastAPI schemas
            ├── services/
            │   └── api.service.ts  # HTTP client communicating with FastAPI backend
            └── pages/
                ├── dashboard/      # Home dashboard (real stats, activity, upload CTA)
                ├── upload/         # Drag-and-drop MRI upload, preview, metadata, analyze
                ├── results/        # Analysis results, slice flag, summary, radiologist review
                ├── evaluation/     # Accuracy, precision, recall, F1, confusion matrix
                └── integration/    # ML model integration status & config templates
```

---

## Getting Started

### Prerequisites

- **Python 3.10+** (for the FastAPI backend)
- **Node.js 18+** & **npm** (for the Angular frontend)

### 1. Run the Python Backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

- API base URL: `http://127.0.0.1:8000`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

> Optional ML framework: uncomment and install `tensorflow`, `torch`, or `onnxruntime` in `backend/requirements.txt` to match the trained model format.

### 2. Run the Angular Frontend

```powershell
cd frontend
npm install
npm start
```

- UI URL: `http://localhost:4200`
- Note: The Angular dev server proxies `/api` requests to `http://127.0.0.1:8000` via `proxy.conf.json`.

---

## ML Developer Integration Guide

Until the ML developer supplies their artifacts, the app operates honestly in **Awaiting Model Integration** mode — uploads, image validation, metadata inspection, history tracking, and summary generation all work with real data and zero fabricated AI outputs.

To enable live AI inference and evaluation metrics:

1. **Place the trained model** inside `backend/models/` (e.g., `trained_model.keras`, `trained_model.h5`, `trained_model.pt`, `trained_model.pth`, or `trained_model.onnx`).
2. **Copy `backend/models/model_config.example.json` → `backend/models/model_config.json`** and fill in:
   - `model_name`, `model_version`, `framework`, `model_file`
   - `class_labels` (exact training label order)
   - `flagging_classes` and/or `flag_threshold`
   - `apply_softmax` and `score_calibrated` (`true` only if calibrated on a held-out set)
   - `preprocessing` (`input_size`, `color_mode`, `normalization`, `channel_order`, `add_batch_dim`, `dtype`)
3. **(Optional) Custom Python inference hook:** add `backend/models/custom_predict.py` exporting `predict(image_bytes, filename, metadata, config)`.
4. **Copy `backend/models/evaluation_results.example.json` → `backend/models/evaluation_results.json`** with validated test-set metrics (`accuracy`, `precision`, `recall`, `f1_score`, `confusion_matrix`, `class_labels`).

Refresh the app (or check the **Model Integration** tab) — detection is automatic with no code edits required.

---

## Key API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Service health & model readiness |
| `GET` | `/api/dashboard` | Real dashboard stats & recent scan activity |
| `GET` | `/api/model/status` | ML integration checklist |
| `GET` | `/api/integration/templates` | JSON templates for `model_config.json` & `evaluation_results.json` |
| `POST` | `/api/scans/upload` | Validate MRI image, extract metadata, store preview |
| `POST` | `/api/scans/{scan_id}/analyze` | Run `predict.py` & regenerate `summary.py` |
| `GET` | `/api/scans` | List uploaded scans |
| `GET` | `/api/scans/export.csv` | Export real scan history to CSV (Pandas) |
| `GET` | `/api/scans/{scan_id}` | Fetch scan record, analysis, and structured summary |
| `GET` | `/api/scans/{scan_id}/preview` | Serve sanitized PNG preview |
| `PATCH` | `/api/scans/{scan_id}/review` | Save manual radiologist review status & notes |
| `DELETE` | `/api/scans/{scan_id}` | Delete a scan and preview |
| `GET` | `/api/evaluation` | Return ML evaluation metrics or empty state |
| `GET` | `/api/evaluation/confusion-matrix.png` | Render Matplotlib confusion matrix from real metrics |
