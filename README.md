<<<<<<< HEAD
# Brain MRI Review Assistant (Mars Shot X Hackathon)

> **Disclaimer:** This is a **research and radiologist assistance prototype**, **NOT** a medical diagnosis system.

## Project Structure

```text
MRI-SCAN/
├── dataset/                  # Raw MRI dataset (ignored by Git)
├── notebooks/
│   └── eda.ipynb             # Phase 3: Exploratory Data Analysis
├── models/                   # Generated after running preprocessing/train/evaluate
│   ├── brain_mri_model.keras # Trained CNN model
│   ├── class_names.json      # Class label mapping
│   ├── model_config.json     # Input dimensions & preprocessing config
│   └── evaluation_results.json # Unseen test set metrics
├── src/
│   ├── preprocessing.py      # Phase 2: Load, resize, normalize, stratified split
│   ├── train.py              # Phase 4: CNN training with EarlyStopping
│   ├── evaluate.py           # Phase 5: Evaluation on unseen test set
│   └── predict.py            # Phase 6: Reusable predict_mri(image_path)
├── requirements.txt
└── README.md
```

## Quickstart (Member 1 – AI/ML Pipeline)

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run preprocessing:**
   ```powershell
   python src/preprocessing.py
   ```
3. **Run EDA:** Open `notebooks/eda.ipynb` in VS Code and click **Run All**.
4. **Train the CNN model:**
   ```powershell
   python src/train.py
   ```
5. **Evaluate on unseen test data:**
   ```powershell
   python src/evaluate.py
   ```
6. **Test single-image prediction:**
   ```powershell
   python src/predict.py dataset/dataset/glioma/Tr-glTr_0000.jpg
   ```

---

## Phase 8: Member 2 Integration Handover (Streamlit)

- **Model file:** `models/brain_mri_model.keras`
- **Class names (`models/class_names.json`):** `["glioma", "meningioma", "notumor", "pituitary"]`
- **Input dimensions:** `224 × 224 × 3` (RGB), pixel values normalized to `[0.0, 1.0]`
- **Evaluation results:** `models/evaluation_results.json` (generated after running `src/evaluate.py`)
- **Prediction function:** `from src.predict import predict_mri`

### Example Streamlit Integration

```python


import tempfile
import streamlit as st
from src.predict import predict_mri

st.title("Brain MRI Review Assistant")
uploaded_file = st.file_uploader("Upload a Brain MRI slice (.jpg / .png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.read())
        result = predict_mri(tmp.name)

    st.write("**Predicted Class:**", result["predicted_class"])
    st.write("**Model Score:**", result["model_score"])
    if result["review_flag"]:
        st.warning("Flagged for radiologist review.")
    else:
        st.success("No abnormality flagged (still subject to clinical review).")
```
=======
# Brain MRI Review Assistant (Mars Shot X AI Hackathon)

> **Disclaimer:** This is a **research and radiologist assistance prototype**, **NOT** a medical diagnosis system.

---

## Section 1: First-Time Setup

### Step 1: Open Command Prompt in the Project Folder
```cmd
cd C:\Users\Valli\Documents\MRI-SCAN
```

### Step 2: Install Required Packages
```cmd
pip install -r requirements.txt
```
*(If `pip` or `python` is not recognized, add Python 3.11 to your Windows PATH once, then reopen Command Prompt:)*
```cmd
setx PATH "%PATH%;C:\Users\Valli\AppData\Local\Programs\Python\Python311;C:\Users\Valli\AppData\Local\Programs\Python\Python311\Scripts"
```

---

## Section 2: Run the Web App (If `models/` Already Exists)

If your `models/` folder already has `brain_mri_model.keras`, `class_names.json`, and `evaluation_results.json`, just run:

```cmd
streamlit run frontend_app.py
```

---

## Section 3: Run from Scratch (If `models/` Is Empty)

If `models/` is empty, run these 3 backend steps in order first:

### Step 1: Preprocess the Dataset
```cmd
python src\preprocessing.py
```

### Step 2: Train the AI Model
```cmd
python src\train.py
```

### Step 3: Evaluate the AI Model
```cmd
python src\evaluate.py
```

### Step 4: Start the Web App
```cmd
streamlit run frontend_app.py
```

---

## Section 4: Project Files (Frontend vs. Backend)

- **Frontend (UI):**
  - `frontend_app.py` — Streamlit web dashboard
- **Backend (AI/ML & Logic):**
  - `src/preprocessing.py` — Loads, resizes, normalizes, and splits MRI images
  - `src/train.py` — Trains the CNN model and saves it to `models/`
  - `src/evaluate.py` — Evaluates the model on unseen test images
  - `src/predict.py` — Runs predictions on a single MRI image
  - `backend_summary.py` — Generates the structured radiologist review summary
>>>>>>> e062afe (Bug fixed: Error message on MRI scan)
