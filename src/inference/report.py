"""PDF report: fixed two-page layout for every outcome (nothing is hidden because of low confidence; low confidence is flagged in red).

    python -m src.inference.report --file path\\to\\scan.jpg --name "Aarav Sharma" --age 45 --gender Male
    python -m src.inference.report --pick tumor_outlined          # a validation image (needs parity_check to have run)

Page 1: patient details, RESULT, FINDINGS, IMPRESSION, CONCLUSION.   Page 2: IMAGE ANALYSIS (3 figures) and their explanation.
Library use: build_pdf(assessment, patient, narrative, output=None) -> bytes
Patient ID is generated randomly and checked against outputs/reports/issued_ids.txt so IDs are not reused.
"""
from __future__ import annotations

import argparse
import io
import secrets
import time
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Circle, Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import HRFlowable, Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.inference.assessment import NAMES, Assessment, pct
from src.inference.narrative import Narrative, build_narrative
from src.inference.report_images import HEIGHT, W, render_panels

ROOT = Path(__file__).resolve().parents[2]
ID_REGISTRY = ROOT / "outputs" / "reports" / "issued_ids.txt"
TITLE = "NEUROSCAN AI - BRAIN MRI INTELLIGENCE"
SUBTITLE = "MRI Brain Imaging Report  |  AI-generated research report"
INSTITUTION = ""          # optional line under the letterhead; empty = omitted
EXAMINATION = "MRI Brain (single slice, contrast-enhanced)"
NAVY, INK, GREY, RULE, SHADE = colors.HexColor("#1f3a5f"), colors.HexColor("#1b1f24"), colors.HexColor("#5b6470"), colors.HexColor("#b9c0c9"), colors.HexColor("#eef1f5")
RED, RED_BG = colors.HexColor("#b3261e"), colors.HexColor("#fdeceb")

BASE = ParagraphStyle("base", fontName="Helvetica", fontSize=10, leading=14.5, textColor=INK, spaceAfter=4)
SMALL = ParagraphStyle("small", parent=BASE, fontSize=8.5, leading=11.5, textColor=GREY, spaceAfter=0)
HEAD = ParagraphStyle("head", parent=BASE, fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=NAVY, spaceBefore=12, spaceAfter=2)
LABEL = ParagraphStyle("label", parent=BASE, fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=GREY, spaceAfter=0)
VALUE = ParagraphStyle("value", parent=BASE, fontSize=9.5, leading=12, spaceAfter=0)
BIG = ParagraphStyle("big", parent=BASE, fontName="Helvetica-Bold", fontSize=12.5, leading=15, textColor=NAVY, spaceAfter=0)
CENTER = ParagraphStyle("center", parent=BASE, alignment=TA_CENTER)
ITEM = ParagraphStyle("item", parent=BASE, leftIndent=16, firstLineIndent=-16)
ALERT = ParagraphStyle("alert", parent=BASE, fontSize=9.5, leading=13, textColor=colors.HexColor("#5c1410"), spaceAfter=0)


def new_patient_id() -> str:
    """Random ID such as BMI-4829163, never reused (checked against a local registry file)."""
    ID_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    used = set(ID_REGISTRY.read_text(encoding="utf-8").split()) if ID_REGISTRY.exists() else set()
    while True:
        candidate = f"BMI-{secrets.randbelow(9_000_000) + 1_000_000}"
        if candidate not in used:
            with ID_REGISTRY.open("a", encoding="utf-8") as handle:
                handle.write(candidate + "\n")
            return candidate


class NumberedCanvas(canvas.Canvas):
    """Page numbers and report ID on every page, patient header from page 2, and the research-prototype note once (last page)."""

    def __init__(self, *args, footer: str = "", header: str = "", note: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self._saved, self._footer, self._header, self._note = [], footer, header, note

    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved)
        for state in self._saved:
            self.__dict__.update(state)
            self._decorate(total)
            super().showPage()
        super().save()

    def _decorate(self, total: int) -> None:
        width, height = A4
        self.saveState()
        self.setStrokeColor(RULE)
        self.setFillColor(GREY)
        if self._pageNumber > 1:
            self.setFont("Helvetica-Bold", 8)
            self.drawString(1.8 * cm, height - 1.0 * cm, TITLE)
            self.setFont("Helvetica", 8)
            self.drawRightString(width - 1.8 * cm, height - 1.0 * cm, self._header)
            self.line(1.8 * cm, height - 1.2 * cm, width - 1.8 * cm, height - 1.2 * cm)
        self.line(1.8 * cm, 1.4 * cm, width - 1.8 * cm, 1.4 * cm)
        self.setFont("Helvetica", 8)
        self.drawString(1.8 * cm, 0.95 * cm, self._footer)
        self.drawRightString(width - 1.8 * cm, 0.95 * cm, f"Page {self._pageNumber} of {total}")
        if self._pageNumber == total:
            self.setFont("Helvetica-Oblique", 8)
            self.drawCentredString(width / 2, 1.8 * cm, self._note)
        self.restoreState()


def heading(text: str) -> list:
    return [Paragraph(text.upper(), HEAD), HRFlowable(width="100%", thickness=0.6, color=RULE, spaceAfter=4)]


def numbered(items: list) -> list:
    return [Paragraph(f"{i}. {escape(t)}", ITEM) for i, t in enumerate(items, 1)]


def field(value) -> str:
    return escape(str(value).strip()) if value and str(value).strip() else "-"


def alert(title: str, text: str) -> Table:
    size = 0.62 * cm
    icon = Drawing(size, size)
    icon.add(Circle(size / 2, size / 2, size / 2, fillColor=RED, strokeColor=RED))
    icon.add(String(size / 2, size * 0.2, "!", fontName="Helvetica-Bold", fontSize=size * 0.8, fillColor=colors.white, textAnchor="middle"))
    box = Table([[icon, Paragraph(f"<b>{escape(title)}</b> {escape(text)}", ALERT)]], colWidths=[1.1 * cm, 16.3 * cm])
    box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.0, RED), ("BACKGROUND", (0, 0), (-1, -1), RED_BG), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                             ("LEFTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return box


def alert_texts(a: Assessment) -> list:
    """Short fixed safety flags. Each concerns ONE measure only; classification and localisation are flagged independently."""
    out = []
    if a.class_low:
        tail = " A tumour cannot be confidently excluded." if not a.tumour else ""
        out.append(("LOW CLASSIFICATION CONFIDENCE.", f"The confidence of the classification ({pct(a.confidence)}) is below the reliability threshold; "
                                                       f"the result may be inaccurate and must be verified by a radiologist.{tail}"))
    if a.seg_state == "marked" and a.seg_low:
        out.append(("LOW LOCALISATION PROBABILITY.", f"The mean localisation probability of the marked region ({pct(a.seg_certainty)}) is below the level considered reliable; "
                                                     "the marked area may not match the tumour boundary accurately."))
    if a.seg_state == "no_region":
        out.append(("NO DISTINCT REGION MARKED.", "No region reached the probability threshold for marking; the colour map in Figure 3 shows relative likelihood only."))
    return out


def alerts(a: Assessment) -> list:
    return [alert(title, text) for title, text in alert_texts(a)]


def result_table(a: Assessment) -> Table:
    level = lambda text: f"({text.capitalize()})"
    loc = {"marked": "Marked", "no_region": "No distinct region", "na": "Not applicable"}[a.seg_state]
    cert = f"{pct(a.seg_certainty)} {level(a.seg_level)}" if a.seg_state == "marked" else "-"
    rows = [[Paragraph("Tumour classification", LABEL), Paragraph(NAMES[a.label], BIG), Paragraph("Confidence", LABEL), Paragraph(f"{pct(a.confidence)} {level(a.class_level)}", BIG)],
            [Paragraph("Tumour localisation", LABEL), Paragraph(loc, BIG), Paragraph("Mean localisation probability", LABEL), Paragraph(cert, BIG)]]
    table = Table(rows, colWidths=[3.6 * cm, 4.6 * cm, 3.8 * cm, 5.4 * cm])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, RULE), ("BACKGROUND", (0, 0), (0, -1), SHADE), ("BACKGROUND", (2, 0), (2, -1), SHADE),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return table


def build_pdf(a: Assessment, patient: dict | None = None, narrative: Narrative | None = None, output=None) -> bytes | None:
    if a.status != "ok":
        raise ValueError("No report is produced for an image that could not be analysed.")
    patient = dict(patient or {})
    patient.setdefault("patient_id", None)
    narrative = narrative or build_narrative(a)
    now = time.localtime()
    report_id = time.strftime("%Y%m%d-%H%M%S", now)

    story = [Paragraph(TITLE, ParagraphStyle("t", parent=CENTER, fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=NAVY, spaceAfter=0)),
             Paragraph(SUBTITLE, ParagraphStyle("s", parent=CENTER, fontSize=9.5, textColor=GREY, spaceAfter=0))]
    if INSTITUTION:
        story.append(Paragraph(escape(INSTITUTION), ParagraphStyle("i", parent=CENTER, fontSize=9, textColor=GREY, spaceAfter=0)))
    story += [Spacer(1, 4), HRFlowable(width="100%", thickness=1.4, color=NAVY, spaceAfter=8)]
    rows = [[("Patient name", field(patient.get("name"))), ("Patient ID", field(patient.get("patient_id")))],
            [("Age", field(patient.get("age"))), ("Gender", field(patient.get("gender")))],
            [("Date of report", time.strftime("%d-%m-%Y", now)), ("Examination", EXAMINATION)]]
    info = Table([[Paragraph(x[0], LABEL), Paragraph(x[1], VALUE), Paragraph(y[0], LABEL), Paragraph(y[1], VALUE)] for x, y in rows],
                 colWidths=[3.2 * cm, 5.5 * cm, 3.0 * cm, 5.7 * cm])
    info.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, RULE), ("BACKGROUND", (0, 0), (0, -1), SHADE), ("BACKGROUND", (2, 0), (2, -1), SHADE),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story.append(info)

    story += heading("Result") + [result_table(a)]
    for box in alerts(a):
        story += [Spacer(1, 6), box]
    story += heading("Findings") + [Paragraph(escape(t), BASE) for t in narrative.findings]
    story += heading("Impression") + numbered(narrative.impression)
    story += heading("Conclusion") + [Paragraph(escape(t), BASE) for t in narrative.conclusion]

    panels = render_panels(a)
    image_width = 5.7 * cm
    image_height = image_width * HEIGHT / W
    figures = Table([[RLImage(io.BytesIO(png), width=image_width, height=image_height) for png in panels]], colWidths=[5.8 * cm] * 3)
    figures.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    captions = Table([[Paragraph(t, SMALL) for t in ("Figure 1. Input MRI slice", "Figure 2. Classification heatmap", "Figure 3. Tumour localisation")]], colWidths=[5.8 * cm] * 3)
    captions.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 3)]))
    story += [PageBreak()] + heading("Image analysis") + [figures, captions]
    story += heading("Explanation") + [Paragraph(escape(t), BASE) for t in narrative.analysis]
    story += [Spacer(1, 8), Paragraph("- - -  End of report  - - -", ParagraphStyle("e", parent=CENTER, fontSize=8.5, textColor=GREY))]

    header = f"Patient: {patient.get('name') or '-'}   |   ID: {patient.get('patient_id') or '-'}"
    footer = f"Report no. {report_id}"
    note = "Not a diagnosis or a medical device. Results must be reviewed by a qualified doctor."
    buffer = io.BytesIO() if output is None else output
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=2.3 * cm,
                            title="MRI Brain Imaging Report", author="Brain MRI Intelligence")
    doc.build(story, canvasmaker=lambda *args, **kwargs: NumberedCanvas(*args, footer=footer, header=header, note=note, **kwargs))
    return buffer.getvalue() if output is None else None


def pick_image(state: str, index: int):
    import pandas as pd
    from src.classification.dataset import load_manifest
    from src.inference.reliability_study import resolve
    csv = ROOT / "outputs" / "inference" / "parity_validation_per_image.csv"
    if not csv.exists():
        raise SystemExit("Run python -m src.inference.parity_check first (it writes the per-image decisions used by --pick).")
    df = pd.read_csv(csv)
    df = df[df["status"] == state].reset_index(drop=True)
    if df.empty or index >= len(df):
        raise SystemExit(f"No validation image with status '{state}' at index {index} (found {len(df)}).")
    name = df.loc[index, "filename"]
    manifest = load_manifest()
    return resolve(manifest.loc[manifest["filename"] == name, "relative_path"].iloc[0]), name


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a PDF report")
    parser.add_argument("--file", help="path to a scan image")
    parser.add_argument("--pick", choices=["tumor_outlined", "tumor_type_only", "no_tumor", "inconclusive"], help="use a validation image with this app decision")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--name")
    parser.add_argument("--age")
    parser.add_argument("--gender")
    parser.add_argument("--patient-id", help="default: a new random unique ID")
    parser.add_argument("--out")
    args = parser.parse_args()
    if bool(args.file) == bool(args.pick):
        raise SystemExit("Give exactly one of --file or --pick.")
    from src.inference.assessment import assess
    from src.inference.pipeline import Pipeline
    path, name = (Path(args.file), Path(args.file).name) if args.file else pick_image(args.pick, args.index)
    a = assess(Pipeline(), path)
    if a.status != "ok":
        raise SystemExit("No report for an image that cannot be analysed: " + " ".join(e["message"] for e in a.errors))
    print(f"Result: {NAMES[a.label]} ({pct(a.confidence)}, {a.class_level}); localisation: {a.seg_state}"
          + (f" (mean localisation probability {pct(a.seg_certainty)}, {a.seg_level})" if a.seg_certainty is not None else ""))
    narrative = build_narrative(a)
    patient = {"name": args.name, "age": args.age, "gender": args.gender, "patient_id": args.patient_id or new_patient_id()}
    pdf = build_pdf(a, patient, narrative)
    out = Path(args.out) if args.out else ROOT / "outputs" / "reports" / f"report_{patient['patient_id']}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pdf)
    print(f"Saved {out} ({len(pdf) / 1024:.0f} KB); patient ID {patient['patient_id']}")


if __name__ == "__main__":
    main()
