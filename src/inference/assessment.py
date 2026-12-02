"""Report-mode analysis: one image in, everything the report needs out. NOTHING is hidden because of low confidence.

    from src.inference.pipeline import Pipeline
    from src.inference.assessment import assess
    a = assess(Pipeline(), "scan.jpg")

Differences from Pipeline.analyse (which stays the gated, parity-tested app decision):
  * the top class and its calibrated confidence are always reported; low confidence only sets class_low (shown as a warning)
  * when the top class is a tumour, the segmenter always runs; the marked region and its certainty are always reported,
    with seg_level "low" (warning) when the mean localisation probability is below 80%
  * the classification heatmap (Grad-CAM of the predicted class) is always produced
Images that cannot be read, are too small, blank or coloured are still rejected (status "not_suitable").
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

NAMES = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary tumour", "no_tumor": "No tumour"}
NOUN = {"glioma": "a glioma", "meningioma": "a meningioma", "pituitary": "a pituitary tumour"}


# Levels of the mean localisation probability: high >= 95%, good >= 90%, moderate >= 80%, low below 80%.
SEG_LEVELS = (("high", 95), ("good", 90), ("moderate", 80))


def localisation_level(certainty: float) -> str:
    """Judged on the percentage as displayed (rounded), so that '90%' is never shown next to the level of 89.6%."""
    shown = min(99, round(100 * certainty))
    return next((name for name, cut in SEG_LEVELS if shown >= cut), "low")


def pct(value: float) -> str:
    """Percent text; rounded, but never shown above 99% (a score is never a certainty)."""
    return f"{min(99, round(100 * value))}%"


@dataclass
class Assessment:
    status: str = "ok"                       # "ok" | "not_suitable"
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    label: str | None = None                 # top class: glioma | meningioma | pituitary | no_tumor
    confidence: float | None = None          # calibrated
    class_level: str | None = None           # very high | high | moderate | low
    class_low: bool = False
    tumour: bool = False
    seg_state: str = "na"                    # "marked" | "no_region" | "na" (no tumour)
    seg_certainty: float | None = None       # mean probability inside the marked region
    seg_level: str | None = None             # high | good | moderate | low
    seg_low: bool = False
    area_fraction: float | None = None
    parts: int = 0
    solidity: float | None = None
    peak: float | None = None                # highest segmentation probability anywhere
    display: np.ndarray | None = None        # uint8 (512, 512)
    focus512: np.ndarray | None = None       # float32 (512, 512) in [0, 1], Grad-CAM of the predicted class
    mask512: np.ndarray | None = None        # bool (512, 512), cleaned, only when a region is marked
    prob512: np.ndarray | None = None        # float32 (512, 512)
    probs240: np.ndarray | None = None
    seconds: float = 0.0


def assess(pipe, source) -> Assessment:
    from src.classification.calibrate import temper
    from src.classification.dataset import CLASSES
    from src.inference.pipeline import InputError, cls_input, inspect, open_image, seg_input, to_display
    from src.inference.render import clean_mask, describe_mask

    started = time.perf_counter()
    a = Assessment()
    try:
        image = open_image(source)
    except InputError as exc:
        a.status, a.errors = "not_suitable", [{"code": "unreadable", "message": str(exc)}]
        return a
    a.errors, a.warnings, _ = inspect(image)
    if a.errors:
        a.status = "not_suitable"
        return a
    gray = image.convert("L")

    x = cls_input(gray)
    raw = pipe.classify(x)
    p = temper(raw[None, :].copy(), pipe.cal["temperature"])
    p = p / p.sum(axis=1, keepdims=True)
    top = int(p[0].argmax())
    a.label, a.confidence = CLASSES[top], float(p[0, top])
    a.tumour = a.label != "no_tumor"
    a.class_low = a.confidence < pipe.cal["threshold_general"] or (not a.tumour and a.confidence < pipe.cal["threshold_notumor"])
    a.class_level = "low" if a.class_low else "very high" if a.confidence >= 0.98 else "high" if a.confidence >= 0.92 else "moderate"
    a.display = np.asarray(to_display(gray))
    a.focus512 = pipe.focus_map(x, top)

    if a.tumour:
        probs = pipe.segment(seg_input(gray))
        a.probs240, a.peak = probs, float(probs.max())
        mask = probs >= pipe.seg_threshold
        a.area_fraction = float(mask.mean())
        if mask.any() and a.area_fraction >= pipe.seg_cfg["min_area_fraction"]:
            a.seg_state = "marked"
            a.seg_certainty = float(probs[mask].mean())
            prob512 = np.asarray(Image.fromarray(probs.astype(np.float32), mode="F").resize((512, 512), Image.BILINEAR))
            raw_mask = prob512 >= pipe.seg_threshold
            a.mask512, _ = clean_mask(raw_mask)
            a.prob512 = prob512
            info = describe_mask(raw_mask)
            a.parts, a.solidity = info["parts"], info["solidity"]
            a.seg_level = localisation_level(a.seg_certainty)
        else:
            a.seg_state, a.seg_level = "no_region", "low"
            a.prob512 = np.asarray(Image.fromarray(probs.astype(np.float32), mode="F").resize((512, 512), Image.BILINEAR))
        a.seg_low = a.seg_level == "low"
    a.seconds = time.perf_counter() - started
    return a
