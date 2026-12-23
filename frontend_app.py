"""
Brain MRI Review Assistant - Frontend Web Application
------------------------------------------------------
Mars Shot X AI Hackathon Prototype
NOTE: For research and radiologist assistance only. NOT a medical diagnosis system.
Run with: streamlit run frontend_app.py
"""

import json
import tempfile
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from backend_summary import generate_review_summary
from src.predict import predict_mri

EVAL_RESULTS_PATH = Path("models/evaluation_results.json")
CONFUSION_MATRIX_PATH = Path("models/confusion_matrix.png")
SCAN_HISTORY_PATH = Path("models/scan_history.json")
ALLOWED_EXTENSIONS = ["png", "jpg", "jpeg"]

st.set_page_config(
    page_title="Brain MRI Review Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimalist Light Gray & Teal Medical Dashboard Theme
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    .block-container {
        padding-top: 3rem !important;
        zoom: 0.9;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp span, .stApp label,
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
    [data-testid="stExpander"] summary, [data-testid="stCaptionContainer"] {
        color: #0f172a !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] * {
        color: #f8fafc !important;
    }
    .hero-box {
        background: linear-gradient(120deg, #0f766e 0%, #0d9488 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 20px rgba(13, 148, 136, 0.18);
    }
    .hero-box h1, .hero-box p {
        color: #ffffff !important;
    }
    .hero-tag {
        color: #ccfbf1 !important;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }
    .workstation-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #0d9488;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .kpi-title {
        color: #64748b !important;
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
    }
    .kpi-num {
        color: #0f766e !important;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    .pill-flag {
        display: inline-block;
        background: #fef2f2;
        border: 1px solid #ef4444;
        color: #b91c1c !important;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .pill-ok {
        display: inline-block;
        background: #f0fdf4;
        border: 1px solid #22c55e;
        color: #15803d !important;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .notice-bar {
        background: #f0fdfa;
        border: 1px solid #99f6e4;
        color: #115e59 !important;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        font-size: 0.88rem;
        margin-bottom: 1.25rem;
    }
    /* Standard, high-contrast styling for Streamlit error & alert boxes */
    .error-box {
        background-color: #fef2f2;
        border: 1px solid #ef4444;
        border-left: 5px solid #dc2626;
        color: #991b1b !important;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        font-size: 0.92rem;
        font-weight: 500;
        margin: 0.75rem 0;
    }
    .error-box * {
        color: #991b1b !important;
    }
    .info-box {
        background-color: #eff6ff;
        border: 1px solid #3b82f6;
        border-left: 5px solid #2563eb;
        color: #1e40af !important;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        font-size: 0.92rem;
        font-weight: 500;
        margin: 0.75rem 0;
    }
    .info-box * {
        color: #1e40af !important;
    }
    .warning-box {
        background-color: #fffbeb;
        border: 1px solid #f59e0b;
        border-left: 5px solid #d97706;
        color: #92400e !important;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        font-size: 0.92rem;
        font-weight: 500;
        margin: 0.75rem 0;
    }
    .warning-box * {
        color: #92400e !important;
    }
    [data-testid="stAlertContentError"],
    [data-testid="stAlertContentError"] *,
    div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
    div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) * {
        background-color: #fef2f2 !important;
        color: #991b1b !important;
    }
    div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
        border: 1px solid #ef4444 !important;
        border-radius: 10px !important;
    }
    /* File Uploader Dropzone */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #ffffff !important;
        border: 2px dashed #0d9488 !important;
        border-radius: 12px !important;
        color: #0f172a !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #0f172a !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #0d9488 !important;
        color: #ffffff !important;
        border: none !important;
    }
    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploaderFile"] > div,
    [data-testid="stFileUploaderFileData"] {
        background-color: #f0fdfa !important;
        color: #0f172a !important;
    }
    [data-testid="stFileUploaderFile"] {
        border: 1px solid #99f6e4 !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploaderFile"] * {
        color: #0f172a !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

def load_scan_history() -> list:
    if SCAN_HISTORY_PATH.exists():
        try:
            with open(SCAN_HISTORY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_scan_history(history: list):
    SCAN_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SCAN_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if "scan_history" not in st.session_state:
    st.session_state.scan_history = load_scan_history()
if "page" not in st.session_state:
    st.session_state.page = "Home Dashboard"

with st.sidebar:
    st.markdown("## 🧠 NeuroScan AI")
    st.caption("Mars Shot X Hackathon")
    st.divider()
    selected_page = st.radio(
        "Workstation",
        ["Home Dashboard", "Analyze MRI", "Evaluation Dashboard"],
        index=["Home Dashboard", "Analyze MRI", "Evaluation Dashboard"].index(
            st.session_state.page
        ),
    )
    st.session_state.page = selected_page
    st.divider()
    st.caption("Research & radiologist assistance only. Not for clinical diagnosis.")


def render_hero(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-tag">MARS SHOT X • RADIOLOGY WORKSTATION</div>
            <h1 style="margin:0 0 0.3rem 0; font-size:1.9rem;">{title}</h1>
            <p style="margin:0;">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notice():
    st.markdown(
        '<div class="notice-bar">'
        "<strong>Research Prototype:</strong> Assists radiologists by flagging potentially "
        "abnormal MRI slices. Does <strong>not</strong> provide medical diagnoses."
        "</div>",
        unsafe_allow_html=True,
    )


def render_error(message: str):
    st.markdown(
        f'<div class="error-box"><strong>Error:</strong> {message}</div>',
        unsafe_allow_html=True,
    )


def render_info(message: str):
    st.markdown(
        f'<div class="info-box">{message}</div>',
        unsafe_allow_html=True,
    )


def render_warning(message: str):
    st.markdown(
        f'<div class="warning-box"><strong>Warning:</strong> {message}</div>',
        unsafe_allow_html=True,
    )


def render_home():
    render_hero(
        "Brain MRI Review Assistant",
        "AI-assisted slice screening, abnormality flagging, and structured radiologist summaries.",
    )
    render_notice()

    total_reviewed = len(st.session_state.scan_history)
    total_flagged = sum(1 for s in st.session_state.scan_history if s["review_flag"])
    model_ready = "ONLINE" if Path("models/brain_mri_model.keras").exists() else "MISSING"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="workstation-card"><p class="kpi-title">Scans Reviewed</p>'
            f'<p class="kpi-num">{total_reviewed}</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="workstation-card"><p class="kpi-title">Slices Flagged</p>'
            f'<p class="kpi-num">{total_flagged}</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="workstation-card"><p class="kpi-title">CNN Model</p>'
            f'<p class="kpi-num">{model_ready}</p></div>',
            unsafe_allow_html=True,
        )

    if st.button("Open MRI Analyzer", type="primary"):
        st.session_state.page = "Analyze MRI"
        st.rerun()

    st.subheader("Recent Scan Activity")
    if not st.session_state.scan_history:
        render_info("No scans reviewed in this session yet. Click <strong>Open MRI Analyzer</strong> to upload a scan.")
    else:
        st.dataframe(pd.DataFrame(st.session_state.scan_history), use_container_width=True)


def render_analyze():
    render_hero(
        "Analyze Brain MRI",
        "Upload or capture a brain MRI slice for instant AI screening.",
    )

    col_left, col_res = st.columns([1, 2], gap="large")
    with col_left:
        input_mode = st.radio(
            "Input Source",
            ["Upload MRI File", "Use Camera"],
            horizontal=True,
        )
        if input_mode == "Upload MRI File":
            uploaded_file = st.file_uploader("Upload Brain MRI Slice", type=ALLOWED_EXTENSIONS)
        else:
            uploaded_file = st.camera_input("Capture Brain MRI Slice")

    if uploaded_file is None:
        with col_res:
            render_info("Select an MRI image or capture one with your camera to see instant results here.")
        return

    try:
        image = Image.open(uploaded_file)
        width, height = image.size
    except Exception as exc:
        with col_res:
            render_error(f"Invalid or corrupted image file: {exc}")
        return

    if width < 32 or height < 32:
        with col_res:
            render_error(f"Image dimensions ({width}x{height}) are too small for analysis.")
        return

    with col_left:
        st.image(image, caption=f"{uploaded_file.name} ({width}×{height} px)", width=240)
        analyze_clicked = st.button("Analyze MRI", type="primary", use_container_width=True)

    # Automatically run analysis when an image is uploaded, or when Analyze MRI is clicked
    if analyze_clicked or uploaded_file is not None:
        with st.spinner("Running CNN analysis..."):
            suffix = Path(uploaded_file.name).suffix or ".jpg"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                result = predict_mri(tmp_path)
            except FileNotFoundError as exc:
                render_error(f"Model file missing: {exc}")
                return
            except Exception as exc:
                render_error(f"Analysis failed: {exc}")
                return

        scan_id = f"SCAN-{uuid.uuid4().hex[:8].upper()}"
        summary = generate_review_summary(
            scan_id=scan_id,
            prediction=result,
            image_meta={"width": width, "height": height, "filename": uploaded_file.name},
        )

        st.session_state.scan_history.insert(
            0,
            {
                "Scan ID": scan_id,
                "Filename": uploaded_file.name,
                "Predicted Class": result["predicted_class"],
                "Uncalibrated Score": result["model_score"],
                "review_flag": result["review_flag"],
            },
        )
        save_scan_history(st.session_state.scan_history)

        with col_res:
            st.subheader("MRI Analysis Results")
            st.markdown("**Detected Region:** Brain MRI *(Note: This model is trained only on Brain MRI slices)*")
            if result["model_score"] < 0.75:
                render_warning(
                    "Low model confidence — this image may not be a standard Brain MRI slice. "
                    "Please verify the uploaded scan."
                )
            r1, r2, r3 = st.columns(3)
            r1.metric("Model Output", result["predicted_class"])
            r2.metric("Uncalibrated Score", f"{result['model_score']:.2%}")
            with r3:
                st.write("**Slice Review Status**")
                if result["review_flag"]:
                    st.markdown('<span class="pill-flag">FLAGGED FOR REVIEW</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="pill-ok">ROUTINE REVIEW</span>', unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="workstation-card">
                    <p><strong>Scan ID:</strong> {summary['scan_id']} &nbsp;|&nbsp; <strong>Timestamp:</strong> {summary['timestamp']}</p>
                    <p><strong>Analysis Status:</strong> {summary['analysis_status']}</p>
                    <p><strong>Flagged Slices:</strong> {summary['flagged_slices']}</p>
                    <p><strong>Model Observations:</strong> {summary['model_observations']}</p>
                    <p><strong>Radiologist Review Required:</strong> {summary['radiologist_review_required']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("All Class Scores (Uncalibrated)"):
            scores_df = pd.DataFrame(
                list(result["all_class_scores"].items()),
                columns=["Class", "Uncalibrated Score"],
            )
            st.bar_chart(scores_df.set_index("Class"))

        st.caption("Limitations: " + " | ".join(summary["limitations"]))


def render_evaluation():
    render_hero(
        "Model Evaluation Dashboard",
        "Unseen test set metrics computed from the trained CNN model.",
    )
    render_notice()

    if not EVAL_RESULTS_PATH.exists():
        render_warning("Evaluation results not found (<code>models/evaluation_results.json</code>). Run <code>python src/evaluate.py</code> first.")
        return

    with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f'<div class="workstation-card"><p class="kpi-title">Test Accuracy (Unseen Data)</p>'
            f'<p class="kpi-num">{eval_data["accuracy"]:.2%}</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="workstation-card"><p class="kpi-title">Unseen Test Samples</p>'
            f'<p class="kpi-num">{eval_data["test_samples"]}</p></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Per-Class Performance")
    per_class = eval_data.get("per_class_metrics", {})
    if per_class:
        st.dataframe(pd.DataFrame.from_dict(per_class, orient="index"), use_container_width=True)

    if CONFUSION_MATRIX_PATH.exists():
        st.subheader("Confusion Matrix")
        st.image(str(CONFUSION_MATRIX_PATH), width=550)


if st.session_state.page == "Home Dashboard":
    render_home()
elif st.session_state.page == "Analyze MRI":
    render_analyze()
elif st.session_state.page == "Evaluation Dashboard":
    render_evaluation()
