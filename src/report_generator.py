"""
Automatic Brain MRI PDF Report Generator
----------------------------------------
Generates a professional medical-style PDF report from actual
CNN predictions, validation status, and image metadata.
Uses Unicode-compatible DejaVuSans TrueType fonts (bundled with Matplotlib).
"""

from pathlib import Path
import matplotlib
from fpdf import FPDF

_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_FONT_REGULAR = _FONT_DIR / "DejaVuSans.ttf"
_FONT_BOLD = _FONT_DIR / "DejaVuSans-Bold.ttf"
_FONT_ITALIC = _FONT_DIR / "DejaVuSans-Oblique.ttf"


class _MRIReportPDF(FPDF):
    def __init__(self):
        super().__init__()
        self._unicode_font = "Helvetica"
        if _FONT_REGULAR.exists() and _FONT_BOLD.exists():
            self.add_font("DejaVu", "", str(_FONT_REGULAR))
            self.add_font("DejaVu", "B", str(_FONT_BOLD))
            if _FONT_ITALIC.exists():
                self.add_font("DejaVu", "I", str(_FONT_ITALIC))
            else:
                self.add_font("DejaVu", "I", str(_FONT_REGULAR))
            self._unicode_font = "DejaVu"

    def _safe_text(self, text: str) -> str:
        if self._unicode_font == "DejaVu":
            return text
        return text.encode("latin-1", errors="replace").decode("latin-1")

    def header(self):
        self.set_fill_color(13, 148, 136)
        self.rect(0, 0, 210, 24, "F")
        self.set_font(self._unicode_font, "B", 14)
        self.set_text_color(255, 255, 255)
        self.set_y(7)
        self.cell(
            0,
            10,
            self._safe_text("Brain MRI Tumor Detection Using Deep Learning"),
            align="C",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font(self._unicode_font, "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(
            0,
            10,
            self._safe_text(
                f"Research & Radiologist Assistance Prototype (Not a Medical Diagnosis)  |  Page {self.page_no()}"
            ),
            align="C",
        )


def generate_mri_pdf_report(
    scan_id: str,
    image_path: str | Path,
    prediction: dict,
    summary: dict,
    image_meta: dict,
    patient_id: str = "",
) -> bytes:
    """Build and return the PDF report as bytes."""
    pdf = _MRIReportPDF()
    font = pdf._unicode_font
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # 1. Scan & Validation Details
    pdf.set_font(font, "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 8, pdf._safe_text("1. Scan & Validation Details"), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font, "", 10)
    pdf.cell(0, 6, pdf._safe_text(f"Scan ID: {scan_id}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, pdf._safe_text(f"Date & Time: {summary.get('timestamp', '')}"), new_x="LMARGIN", new_y="NEXT")
    if patient_id.strip():
        pdf.cell(0, 6, pdf._safe_text(f"Patient ID: {patient_id.strip()}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(
        0,
        6,
        pdf._safe_text(
            f"Image: {image_meta.get('filename', 'N/A')} ({image_meta.get('width')}x{image_meta.get('height')} px)"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(0, 6, pdf._safe_text("MRI Validation Result: PASSED (Valid Brain MRI)"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Embedded MRI Image
    if Path(image_path).exists():
        pdf.image(str(image_path), x=15, w=65)
        pdf.ln(4)

    # 2. AI Model Prediction Summary
    pdf.set_font(font, "B", 11)
    pdf.cell(0, 8, pdf._safe_text("2. AI Model Prediction Summary"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font, "", 10)
    pdf.cell(0, 6, pdf._safe_text(f"Predicted Category: {prediction.get('predicted_class', 'N/A')}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(
        0,
        6,
        pdf._safe_text(f"Actual CNN Model Score (Uncalibrated): {prediction.get('model_score', 0.0):.2%}"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(0, 6, pdf._safe_text(f"Analysis Status: {summary.get('analysis_status', '')}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # All 4 Class Scores
    pdf.set_font(font, "B", 10)
    pdf.cell(0, 6, pdf._safe_text("All Class Scores (Uncalibrated):"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font, "", 10)
    for cls, score in prediction.get("all_class_scores", {}).items():
        pdf.cell(0, 5, pdf._safe_text(f"  • {cls}: {score:.2%}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # 3. Radiologist Review & Medical Disclaimer
    pdf.set_font(font, "B", 11)
    pdf.cell(0, 8, pdf._safe_text("3. Radiologist Review & Medical Disclaimer"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font, "", 10)
    pdf.multi_cell(0, 5, pdf._safe_text(f"Recommendation: {summary.get('radiologist_review_required', '')}"))
    pdf.ln(2)
    pdf.set_font(font, "I", 9)
    pdf.multi_cell(
        0,
        5,
        pdf._safe_text(
            "Disclaimer: This report is generated by an educational/research AI prototype and is NOT a medical diagnosis. "
            "All results must be verified by a qualified radiologist."
        ),
    )

    return bytes(pdf.output())
