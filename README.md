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
