"""Extra explanations shown ONLY in the web UI (expandable sections). None of this text is part of the PDF.

Static educational text lives here; the case-specific lines are filled from the actual result and from the model configuration, so
thresholds shown to the user are the ones the system really used. MODEL_FACTS are the figures from the project's own evaluation
(held-out test split); update them if the models are retrained. Detailed limitations and validation findings belong in the README / model card.
"""
from __future__ import annotations

from src.inference.assessment import NAMES, Assessment, pct

MODEL_FACTS = {
    "cls_accuracy": "98.5% (95% CI 97.5-99.3%) on 599 held-out test images",
    "seg_dice": "0.868 (95% CI 0.854-0.882) on 466 held-out tumour test images",
    "seg_dice_glioma": "0.778",
}

ABOUT = {
    "glioma": "Gliomas are tumours that start in glial cells, the supporting cells of the brain. They vary widely, from slow-growing to fast-growing types, and often have less well-defined edges than other brain tumours. Imaging can suggest a glioma, but the exact type and grade can only be determined by examining a tissue sample.",
    "meningioma": "Meningiomas arise from the meninges, the membranes that cover the brain and spinal cord. They are among the most common primary brain tumours in adults, are usually slow-growing and are often well defined on MRI. Many cause no symptoms and are found by chance; whether and how to act depends on size, position and symptoms, which only the treating doctors can judge.",
    "pituitary": "Pituitary tumours (adenomas) arise in the pituitary gland, a small gland at the base of the brain that controls many hormones. Most are not cancerous. Some produce excess hormones and some press on nearby structures, which can affect hormone levels or vision. Assessment usually includes blood hormone tests and a dedicated pituitary MRI.",
    "no_tumor": "No glioma, meningioma or pituitary tumour pattern was found on this slice. A single slice covers only a small part of the brain, and conditions that look different from these three tumour types are outside what this system looks for.",
}

OUTLINE = {"smooth": "a smooth outline (a regular, well-defined edge)", "lobulated": "a lobulated outline (a wavy edge with rounded bulges)",
           "irregular": "an irregular outline (an uneven, ragged edge)"}


def _level_text(level: str, what: str) -> str:
    return {"very high": f"{what} is very high.", "high": f"{what} is high.", "good": f"{what} is good.", "moderate": f"{what} is moderate; treat the result with some care.",
            "low": f"{what} is low, below 80%. The result may well be wrong."}[level]


def learn(a: Assessment, cal: dict | None = None, seg_cfg: dict | None = None) -> dict:
    cal, seg_cfg = cal or {}, seg_cfg or {}
    thr_general, thr_none = cal.get("threshold_general", 0.84), cal.get("threshold_notumor", 0.90)
    temperature = cal.get("temperature")
    name = NAMES[a.label]

    classification = {
        "plain": [
            ABOUT[a.label] + " (General information, not a statement about this patient.)",
            f"Confidence for this slice: {pct(a.confidence)} ({a.class_level}). Confidence shows how strongly the system favours this category over the other three on this one slice. "
            "It is not the chance that the patient has this tumour.",
            _level_text(a.class_level, "The classification confidence"),
        ],
        "technical": [
            "Method: a small image-recognition network (EfficientNet-B0) looks at the slice, converted to grey-scale and resized to 224 x 224 pixels, and scores the four categories "
            "(glioma, meningioma, pituitary tumour, no tumour). The highest score is the predicted category.",
            ("Confidence is calibrated: raw scores were rescaled (temperature scaling" + (f", T = {temperature:.3f}" if temperature else "") + ") on validation images so that stated confidence "
             "matches how often the system was right on those images."),
            f"A result is flagged for extra review when confidence is below {thr_general:.0%} (below {thr_none:.0%} for 'no tumour').",
            f"Accuracy on held-out test images: {MODEL_FACTS['cls_accuracy']} (images were split by image, not by patient).",
        ],
    }

    if a.seg_state == "marked":
        loc_plain = [
            f"A tumour region was marked, covering about {100 * a.area_fraction:.1f}% of the slice, with " + OUTLINE.get(
                "smooth" if (a.solidity or 0) >= 0.93 else "lobulated" if (a.solidity or 0) >= 0.85 else "irregular") + ".",
            f"Mean localisation probability: {pct(a.seg_certainty)} ({a.seg_level}). For every pixel inside the marked region the system estimates the probability that it is tumour; "
            "this value is the average of those estimates. It describes how sure the system is about the marked area, and it is separate from the classification confidence.",
            _level_text(a.seg_level, "The localisation probability"),
            "The area is a share of this one slice, not a measured size in millimetres.",
        ]
    elif a.seg_state == "no_region":
        loc_plain = ["No area was sure enough to be marked as tumour, so Figure 3 shows a likelihood map instead: bright colours are places where the system sees some chance of tumour.",
                     f"The highest likelihood anywhere on the slice was {pct(a.peak)}.",
                     "This does not change the classification result, which is reported separately."]
    else:
        loc_plain = ["Localisation is performed only when a tumour category is predicted, so there is nothing to mark on this slice."]
    localisation = {
        "plain": loc_plain,
        "technical": [
            "Method: a second network (U-Net++ with a ResNet18 encoder) estimates, for every pixel, the probability of tumour. Pixels at or above "
            f"{seg_cfg.get('probability_threshold', 0.45):.2f} form the marked region.",
            "Levels of the mean localisation probability: high 95% and above, good 90% to 94.9%, moderate 80% to 89.9%, low below 80%.",
            f"Overlap with expert outlines (Dice score) on held-out tumour scans: {MODEL_FACTS['seg_dice']}; glioma has the lowest score of the three types (Dice {MODEL_FACTS['seg_dice_glioma']}).",
            "Localisation is run only when a tumour category is predicted, because the network was trained on scans that contain tumours.",
        ],
    }

    heat_plain = ["Red and yellow show the regions that influenced the classification the most, green an intermediate influence and blue the least.",
                  "The heatmap answers 'what did the system look at to reach this category?'. It is an approximate guide and does not outline the tumour. For where the tumour is, use Figure 3."]
    if not a.tumour:
        heat_plain.append("For a 'no tumour' result the heatmap shows which regions influenced that decision; there is no tumour to compare it with.")
    heatmap = {
        "plain": heat_plain,
        "technical": [
            "Method: Grad-CAM, applied to the last convolutional stage of the classifier (a 7 x 7 grid) for the predicted category and enlarged to the picture size, which is why it looks coarse and blurry.",
            "Several heatmap methods (including finer 14 x 14 and 28 x 28 grids) were compared on validation scans, and the one used was chosen by a fixed rule.",
        ],
    }
    inputs = {
        "plain": ["The scan is shown as submitted, resized to 512 x 512 pixels for display and analysis.",
                  "The system is built for single 2D T1-weighted MRI slices of the brain taken with contrast. Other image types may give meaningless results."]
        + [w["message"] for w in a.warnings if isinstance(w, dict) and w.get("message")],
        "technical": ["Basic input checks reject unreadable, tiny, blank or colour images. They are simple checks, not a guarantee that the scan is suitable."],
    }

    low = a.class_low or a.seg_low or a.seg_state == "no_region"
    questions = (["Does the complete MRI study (all slices and sequences) show the same finding?", "Is further imaging or a specialist review needed?",
                  "What else could this appearance represent besides the suggested type?", "What follow-up, if any, do you advise?"] if a.tumour else
                 ["Does the complete MRI study show anything that this single-slice analysis could not assess?", "Do my symptoms need further evaluation even if this slice looks normal?"])
    if low:
        questions.append("Because part of this result is flagged as low reliability, could a radiologist review the original scan?")
    limits = ["It looks at one 2D slice, not the whole brain.", "It knows only three tumour types. Other conditions are not assessed.",
              "Tested on one public image collection, with no separate patient-level or hospital validation.",
              "Confident mistakes happen and are not flagged.", "It cannot tell the exact tumour grade, size in millimetres, side or position in the brain.",
              "It is a research prototype. It is not a diagnosis and not a medical device."]
    reading = ["Result: the two headline answers: which category the system chose, and whether it marked a region.",
               "Findings: what was observed on the slice. Impression: how the system interprets it. Conclusion: what to do next and the limits.",
               "Classification confidence and mean localisation probability are separate measures. One can be high while the other is low; each is flagged on its own."]
    return {"classification": classification, "localisation": localisation, "heatmap": heatmap, "input": inputs, "questions": questions, "limits": limits, "reading": reading}
