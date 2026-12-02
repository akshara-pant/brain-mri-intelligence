"""Plain-language explanations for the app and the PDF report. Deterministic templates; no language model is involved.

    explain(summary, plane=None) -> dict      summary = Pipeline.analyse(...).summary()
    python -m src.inference.explain           prints the texts for every decision state (no models needed)

Rules for the wording: positive and calm, never a diagnosis, never a claim the model cannot support (no sizes, sides,
severity or treatment advice). Confidence is the CALIBRATED confidence. A "research prototype, not a medical device"
line is always present.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "models" / "inference_config.json"

NAMES = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary tumor", "no_tumor": "No tumor"}
NOUN = {"glioma": "a glioma", "meningioma": "a meningioma", "pituitary": "a pituitary tumor"}
TYPE_INFO = {
    "glioma": "Gliomas start in the glial cells, the supporting cells of the brain.",
    "meningioma": "Meningiomas usually start in the meninges, the thin layers that cover the brain.",
    "pituitary": "Pituitary tumors start in the pituitary gland, a small gland at the base of the brain.",
}
PLANES = {"ax": "Axial", "co": "Coronal", "sa": "Sagittal", "axial": "Axial", "coronal": "Coronal", "sagittal": "Sagittal"}

# Reported results of the selected models (test split, image-level split without patient IDs; see the model card).
PERFORMANCE = {"classification_accuracy": 0.985, "classification_ci": (0.975, 0.993), "classification_images": 599,
               "segmentation_dice": 0.868, "segmentation_ci": (0.854, 0.882), "segmentation_images": 466}
FALLBACK_BAND_DICE = {"high": 0.950, "moderate": 0.857}

DISCLAIMER = ("Research prototype. This is not a medical device and not a diagnosis. Only a qualified doctor can interpret a scan, "
              "and every result here needs to be reviewed by one.")
NEXT_STEPS = ["Share this result and the original scan with your doctor or radiologist.",
              "Do not make any medical decision based on this tool alone."]

GLOSSARY = {
    "MRI slice": "A single flat picture taken through the brain. A full MRI scan is made of many slices; this tool looks at one slice at a time.",
    "T1 contrast-enhanced": "A type of MRI picture taken after a contrast dye is given, which makes some tumors easier to see. This tool was trained on this type of picture.",
    "Classification": "Deciding what kind of picture this is: glioma, meningioma, pituitary tumor, or no tumor.",
    "Segmentation": "Marking exactly which part of the picture the model thinks is tumor.",
    "Confidence": "How sure the model is about its answer. It is adjusted (calibrated) so that, on our test scans, answers given with about 90% confidence were right about 90% of the time.",
    "Outline certainty": "How sure the model is about the marked area. It is shown only when it is high enough; otherwise no outline is drawn.",
    "Focus map": "A colour picture showing which parts of the scan influenced the model's choice of tumor type. It is approximate and is not the edge of the tumor.",
    "Overlap score (Dice)": "A score from 0 to 1 that compares the model's marked area with an expert's outline. 1 means identical.",
    "Inconclusive": "The model is not sure enough to answer, so the tool says so instead of guessing.",
}

FAQ = [
    ("What does this tool do?", "It looks at one brain MRI slice and tells you which of three tumor types it resembles, or that it sees no tumor pattern. When it is sure enough, it also marks where the tumor is."),
    ("Is this a diagnosis?", "No. It is a research prototype that was tested on a public image collection. Only a doctor can interpret a scan."),
    ("Why does it sometimes say it cannot determine the result?", "Because it is built to say so when it is not sure enough, instead of showing something that might mislead."),
    ("What does the coloured focus map mean?", "It shows roughly which parts of the scan influenced the model's choice of tumor type. It is approximate and is not the edge of the tumor."),
    ("Is my scan stored or sent anywhere?", "No. The analysis runs on this computer and the image is not saved."),
    ("What should I do with the result?", "Share it, with the original scan, with your doctor or radiologist."),
]


def _band_dice() -> dict:
    try:
        bands = json.loads(CONFIG.read_text(encoding="utf-8"))["segmentation"]["validation_bands"]
        return {"high": float(bands["high"]["mean_dice"]), "moderate": float(bands["moderate"]["mean_dice"])}
    except Exception:
        return dict(FALLBACK_BAND_DICE)


def confidence_words(confidence: float) -> str:
    return "very high" if confidence >= 0.98 else "high" if confidence >= 0.92 else "moderate"


def model_facts() -> list[dict]:
    p = PERFORMANCE
    return [
        {"label": "Type of scan", "value": "2D T1 contrast-enhanced brain MRI slices"},
        {"label": "Classification", "value": f"EfficientNet-B0; {100 * p['classification_accuracy']:.1f}% of {p['classification_images']} held-out test images correct "
                                             f"(95% range {100 * p['classification_ci'][0]:.1f}-{100 * p['classification_ci'][1]:.1f}%)"},
        {"label": "Tumor marking", "value": f"U-Net++; overlap score {p['segmentation_dice']:.2f} with expert outlines on {p['segmentation_images']} held-out test images "
                                           f"(95% range {p['segmentation_ci'][0]:.2f}-{p['segmentation_ci'][1]:.2f})"},
        {"label": "When unsure", "value": "The tool says \"cannot determine reliably\" instead of guessing"},
        {"label": "Privacy", "value": "Processed on this computer; the image is not stored"},
        {"label": "Status", "value": "Research prototype; not a medical device"},
    ]


def _pct(value) -> int | None:
    return None if value is None else int(round(100 * value))


def explain(summary: dict, plane: str | None = None) -> dict:
    status = summary["status"]
    cls, seg = summary["classification"], summary["segmentation"]
    label, confidence = cls["label"], cls["confidence"]
    plane_name = PLANES.get(str(plane).lower()) if plane else None
    band_dice = _band_dice()
    out = {"state": status, "plane": plane_name, "disclaimer": DISCLAIMER, "next_steps": NEXT_STEPS,
           "warnings": [w["message"] for w in summary.get("warnings", [])], "result": None, "outline": None}

    # ---- headline
    if status == "not_suitable":
        out.update(tone="unsuitable", headline="This image cannot be analysed",
                   subheadline=" ".join(e["message"] for e in summary["errors"]) or "The file is not a usable MRI slice.")
    elif status == "inconclusive":
        out.update(tone="undetermined", headline="Cannot determine reliably",
                   subheadline="The model is not sure enough to give an answer for this image. We would rather say so than show a result that might mislead.")
    elif status == "no_tumor":
        out.update(tone="clear", headline="No tumor pattern detected",
                   subheadline="The model did not find a pattern matching the tumor types it knows: glioma, meningioma and pituitary tumor.")
    else:
        out.update(tone="finding", headline=f"The scan shows a pattern that looks like {NOUN[label]}",
                   subheadline=("The model also marked where it thinks the tumor is." if status == "tumor_outlined"
                                else "The exact outline could not be shown reliably, so none is drawn."))

    # ---- classification block (scores only when the model answered)
    if cls["answered"]:
        scores = sorted(cls["scores"].items(), key=lambda kv: -kv[1])
        out["result"] = {
            "label": label, "name": NAMES[label], "confidence_percent": _pct(confidence), "confidence_words": confidence_words(confidence),
            "confidence_note": ("This confidence is calibrated: on our test scans, answers given with about this confidence were right about this often. "
                                "Results on other scans can differ."),
            "scores": [{"key": k, "name": NAMES[k], "percent": _pct(v), "is_top": k == label} for k, v in scores],
            "about_type": TYPE_INFO.get(label)}

    # ---- outline block
    if status == "tumor_outlined":
        band = seg["band"]
        out["outline"] = {"shown": True, "badge": band.capitalize(), "certainty_percent": _pct(seg["certainty"]), "area_percent": round(seg["area_percent"], 2),
                          "text": (f"Outline certainty: {band.capitalize()}. In our validation tests, outlines with this certainty matched expert outlines "
                                   f"with an average overlap score of {band_dice[band]:.2f} (1.00 would be identical)."),
                          "withheld_text": None}
    elif status == "tumor_type_only":
        reason = ("The model could not find a clear region to outline." if seg["withheld_reason"] == "no_region"
                  else "The model was not certain enough about the exact edges.")
        out["outline"] = {"shown": False, "badge": None, "certainty_percent": None, "area_percent": None, "text": None,
                          "withheld_text": f"{reason} To avoid showing something misleading, the tool does not draw an outline for this image."}

    # ---- steps ("what happened")
    notes = len(out["warnings"])
    steps = [{"title": "Checked the image", "state": "stopped" if status == "not_suitable" else "done",
              "text": (out["subheadline"] if status == "not_suitable" else
                       "The image looks like a usable MRI slice." + (f" {notes} note(s) are listed below the result." if notes else ""))}]
    if status != "not_suitable":
        steps.append({"title": "Looked for a tumor pattern", "state": "done" if status != "inconclusive" else "unsure",
                      "text": {"no_tumor": "The classification model looked at the whole slice and found no tumor pattern.",
                               "inconclusive": "The classification model could not settle on an answer."}.get(
                          status, f"The classification model looked at the whole slice and recognised a pattern that resembles {NOUN.get(label, 'a tumor')}.")})
        if status == "inconclusive":
            steps.append({"title": "Checked how sure it is", "state": "unsure",
                          "text": ("The model leans towards \"no tumor\" but is not sure enough to say the scan is clear, so it does not say so."
                                   if cls["inconclusive_reason"] == "tumor_not_excluded" else
                                   "The model's confidence is below the level we require before showing an answer.")})
        else:
            steps.append({"title": "Checked how sure it is", "state": "done",
                          "text": f"Confidence {_pct(confidence)}% ({confidence_words(confidence)}). This number is calibrated against test scans."})
        if status == "tumor_outlined":
            steps.append({"title": "Marked where the tumor is", "state": "done",
                          "text": f"The segmentation model marked the area. Outline certainty: {seg['band'].capitalize()}."})
        elif status == "tumor_type_only":
            steps.append({"title": "Marked where the tumor is", "state": "withheld", "text": out["outline"]["withheld_text"]})
        else:
            steps.append({"title": "Marked where the tumor is", "state": "skipped",
                          "text": "Not needed: the tool only marks a tumor after it has answered that there is one."})
    out["steps"] = steps

    # ---- what it means
    meaning = {
        "tumor_outlined": [f"The model recognised the pattern of {NOUN.get(label)} and marked the area it believes is tumor.",
                           "This is an automatic reading to support a doctor's review, not a diagnosis. A doctor looks at the full scan and your history."],
        "tumor_type_only": [f"The model recognised the pattern of {NOUN.get(label)}, but it could not mark the exact area reliably, so no outline is shown.",
                            "This is an automatic reading to support a doctor's review, not a diagnosis."],
        "no_tumor": ["The model did not find a pattern that matches the tumor types it was trained on.",
                     "This does not rule out other conditions, and it does not replace a doctor's review of the full scan."],
        "inconclusive": ["The model is not sure enough about this image, so it gives no answer. This can happen with unusual images or ones that fall between patterns.",
                         "Please ask a doctor or radiologist to review the scan."],
        "not_suitable": ["Please upload a single grey-scale brain MRI slice as a JPG or PNG picture."]}[status]
    out["meaning"] = meaning

    # ---- viewer
    has_focus = bool(summary.get("has_focus_map"))
    outlined = status == "tumor_outlined"
    off = ("Not available: the tool does not draw a tumor area for this image." if status != "not_suitable" else "Not available.")
    focus_off = "Not available for this result."
    out["views"] = [] if status == "not_suitable" else [
        {"id": "original", "label": "Original", "available": True, "legend": "The scan as uploaded, resized to 512 x 512 pixels for the model.", "why_unavailable": None},
        {"id": "mask", "label": "Tumor mask", "available": outlined, "legend": "White is the area the model marks as tumor; black is everything else.", "why_unavailable": None if outlined else off},
        {"id": "outline", "label": "Outline", "available": outlined, "legend": "A green line around the area the model marks as tumor.", "why_unavailable": None if outlined else off},
        {"id": "fill", "label": "Colour fill", "available": outlined, "legend": "A soft colour over the marked area. Stronger colour means the model is more sure that spot is tumor.", "why_unavailable": None if outlined else off},
        {"id": "focus", "label": "Focus map", "available": has_focus,
         "legend": ("Red and yellow parts influenced the model's choice of tumor type most; blue parts influenced it least. This is an approximate, coarse view. "
                    "It is not the edge of the tumor and it can also highlight the brain around it."), "why_unavailable": None if has_focus else focus_off},
        {"id": "both", "label": "Outline + focus", "available": outlined and has_focus,
         "legend": "The green outline shows where the model marks the tumor; the colours show what influenced the choice of type. They answer different questions.",
         "why_unavailable": None if (outlined and has_focus) else off}]
    out["model_facts"] = model_facts()
    return out


def _sample(status: str) -> dict:
    base = {"status": status, "errors": [], "warnings": [{"code": "not_512", "message": "The image is 640 x 640 pixels; the model was trained mostly on 512 x 512 slices."}],
            "classification": {"answered": False, "label": None, "confidence": None, "scores": None, "inconclusive_reason": None},
            "segmentation": {"ran": False, "outline_shown": False, "certainty": None, "band": None, "area_percent": None, "withheld_reason": None},
            "has_focus_map": False}
    scores = {"glioma": 0.012, "meningioma": 0.961, "no_tumor": 0.005, "pituitary": 0.022}
    if status == "tumor_outlined":
        base["classification"].update(answered=True, label="meningioma", confidence=0.961, scores=scores)
        base["segmentation"].update(ran=True, outline_shown=True, certainty=0.985, band="high", area_percent=1.4)
        base["has_focus_map"] = True
    elif status == "tumor_type_only":
        base["classification"].update(answered=True, label="glioma", confidence=0.93, scores={"glioma": 0.93, "meningioma": 0.04, "no_tumor": 0.01, "pituitary": 0.02})
        base["segmentation"].update(ran=True, withheld_reason="low_certainty")
        base["has_focus_map"] = True
    elif status == "no_tumor":
        base["classification"].update(answered=True, label="no_tumor", confidence=0.97, scores={"glioma": 0.01, "meningioma": 0.01, "no_tumor": 0.97, "pituitary": 0.01})
    elif status == "inconclusive":
        base["classification"].update(inconclusive_reason="low_confidence")
    else:
        base["errors"] = [{"code": "colour", "message": "This looks like a colour picture, not a grey-scale MRI slice."}]
    return base


if __name__ == "__main__":
    for state in ("tumor_outlined", "tumor_type_only", "no_tumor", "inconclusive", "not_suitable"):
        e = explain(_sample(state), plane="ax")
        print(f"\n===== {state} (tone: {e['tone']}) =====\n{e['headline']}\n{e['subheadline']}")
        if e["result"]:
            r = e["result"]
            print(f"Result: {r['name']}, confidence {r['confidence_percent']}% ({r['confidence_words']}); scores: " + ", ".join(f"{s['name']} {s['percent']}%" for s in r["scores"]))
        if e["outline"]:
            print("Outline: " + (e["outline"]["text"] or e["outline"]["withheld_text"]))
        for s in e["steps"]:
            print(f"  [{s['state']}] {s['title']}: {s['text']}")
        print("Meaning: " + " ".join(e["meaning"]))
        print("Views available: " + ", ".join(v["id"] for v in e["views"] if v["available"]))
    print("\nModel facts:")
    for fact in model_facts():
        print(f"  {fact['label']}: {fact['value']}")