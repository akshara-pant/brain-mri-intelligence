"""The app's analysis pipeline: one image in, one decision out. No web or PDF code lives here.

    from src.inference.pipeline import Pipeline
    pipe = Pipeline()
    result = pipe.analyse("scan.jpg", include_focus=True)   # path, Path or file-like object (e.g. io.BytesIO of an upload)
    result.summary()                                        # JSON-safe dict for the web UI / PDF

Decision states (result.status):
  not_suitable     the file cannot be analysed (unreadable, too small, blank, colour picture)
  inconclusive     calibrated confidence below the thresholds in calibration.json; nothing else is shown
  no_tumor         classifier answered "no tumor" with enough confidence; no outline is computed
  tumor_outlined   classifier answered a tumor type AND the outline certainty passed the reliability-study threshold
  tumor_type_only  classifier answered a tumor type but the outline is withheld (low certainty or tiny region)

Images for the viewer (all 512 x 512):
  display   the scan as the segmenter sees it (uint8)
  mask512 / prob512   tumor localisation from the segmenter; only when the outline is shown (status tumor_outlined)
  focus512  coarse Grad-CAM "what influenced the type decision"; only with include_focus=True and a tumor type answered

Preprocessing is the same as in training: classifier = original size -> 224 px (PIL bilinear), 1 channel;
segmenter = 512 px (bilinear if needed) -> 240 px (antialiased bilinear). Thresholds come from the two JSON files in models/.
The input checks are simple safety heuristics, NOT an out-of-distribution detector.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.classification.calibrate import decide, temper
from src.classification.common import RUNTIME as CLS_RUNTIME, apply_runtime, build_model
from src.classification.dataset import CLASSES, IMG_SIZE as CLS_SIZE, ROOT
from src.inference.reliability_study import load_segmenter
from src.segmentation import train_unetpp as tr

DISPLAY_SIZE = 512
NO_TUMOR_INDEX = CLASSES.index("no_tumor")
# Input-check policy values (heuristics; chosen to reject obvious non-MRI input while keeping every BRISC image).
MIN_SIDE = 128             # pixels
MAX_COLOUR = 12.0          # mean absolute difference between colour channels (0-255) above which the picture is "coloured"
MIN_STD = 0.03             # grey-level standard deviation (0-1) below which the picture is "blank"
BRIGHT_BORDER = 0.35       # median grey level of the outer 5% above which a warning is raised
ASPECT_TOLERANCE = 0.02


class InputError(Exception):
    pass


def open_image(source) -> Image.Image:
    try:
        image = Image.open(source)
        image.load()
    except Exception as exc:
        raise InputError("The file could not be read as an image.") from exc
    if image.mode in ("I", "I;16", "F"):
        a = np.asarray(image, dtype=np.float64)
        lo, hi = float(a.min()), float(a.max())
        image = Image.fromarray((((a - lo) / (hi - lo)) * 255 if hi > lo else np.zeros_like(a)).astype(np.uint8))
    return image


def inspect(image: Image.Image) -> tuple[list, list, dict]:
    """Returns (errors, warnings, facts); errors make the image not suitable."""
    errors, warnings = [], []
    width, height = image.size
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    colour = float((np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])).mean() / 2)
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255
    border = max(1, int(0.05 * min(width, height)))
    edge = np.concatenate([gray[:border].ravel(), gray[-border:].ravel(), gray[:, :border].ravel(), gray[:, -border:].ravel()])
    facts = {"width": int(width), "height": int(height), "colour_difference": round(colour, 2),
             "grey_std": round(float(gray.std()), 4), "border_median": round(float(np.median(edge)), 4)}
    if min(width, height) < MIN_SIDE:
        errors.append({"code": "too_small", "message": f"The image is only {width} x {height} pixels, which is too small to analyse reliably."})
    if gray.std() < MIN_STD:
        errors.append({"code": "blank", "message": "The image is almost uniform, so there is nothing to analyse."})
    if colour > MAX_COLOUR:
        errors.append({"code": "colour", "message": "This looks like a colour picture, not a grey-scale MRI slice."})
    if abs(width / height - 1) > ASPECT_TOLERANCE:
        warnings.append({"code": "not_square", "message": f"The image is not square ({width} x {height}); it is stretched to a square before analysis."})
    if (width, height) != (DISPLAY_SIZE, DISPLAY_SIZE):
        warnings.append({"code": "not_512", "message": f"The image is {width} x {height} pixels; the model was trained mostly on 512 x 512 slices."})
    if float(np.median(edge)) > BRIGHT_BORDER:
        warnings.append({"code": "bright_border", "message": "The image border is bright; the model was trained on scans with a dark background."})
    return errors, warnings, facts


def to_display(gray: Image.Image) -> Image.Image:
    return gray if gray.size == (DISPLAY_SIZE, DISPLAY_SIZE) else gray.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.BILINEAR)


def seg_input(gray: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(to_display(gray), dtype=np.uint8).copy()).float().div_(255)[None, None]
    return F.interpolate(x, size=(tr.IMG_SIZE, tr.IMG_SIZE), mode="bilinear", align_corners=False, antialias=True)


def cls_input(gray: Image.Image) -> torch.Tensor:
    small = gray.resize((CLS_SIZE, CLS_SIZE), Image.BILINEAR)
    return torch.from_numpy(np.asarray(small, dtype=np.uint8).copy()).float().div_(255)[None, None]


@dataclass
class Result:
    status: str = "not_suitable"
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    answered: bool = False
    label: str | None = None
    confidence: float | None = None              # calibrated
    scores: dict | None = None                   # calibrated class probabilities; only when the classifier answered
    inconclusive_reason: str | None = None       # "low_confidence" | "tumor_not_excluded"
    raw_probs: np.ndarray | None = None          # uncalibrated softmax (for tests)
    debug_scores: dict | None = None             # calibrated scores, kept for tests only; never shown for inconclusive cases
    seg_ran: bool = False
    outline_shown: bool = False
    certainty: float | None = None
    band: str | None = None                      # "high" | "moderate"
    area_fraction: float | None = None
    withheld_reason: str | None = None           # "no_region" | "low_certainty"
    probs240: np.ndarray | None = None           # raw segmentation probabilities (for tests); the UI must use only the arrays below
    display: np.ndarray | None = None            # uint8 (512, 512)
    mask512: np.ndarray | None = None            # bool (512, 512), only when the outline is shown
    prob512: np.ndarray | None = None            # float32 (512, 512), only when the outline is shown
    focus512: np.ndarray | None = None           # float32 (512, 512) in [0, 1], only when requested and a tumor type was answered
    seconds: float = 0.0

    def summary(self) -> dict:
        return {"status": self.status, "errors": self.errors, "warnings": self.warnings, "input": self.facts,
                "classification": {"answered": self.answered, "label": self.label, "confidence": self.confidence,
                                   "scores": self.scores, "inconclusive_reason": self.inconclusive_reason},
                "segmentation": {"ran": self.seg_ran, "outline_shown": self.outline_shown, "certainty": self.certainty,
                                 "band": self.band, "area_percent": None if self.area_fraction is None else 100 * self.area_fraction,
                                 "withheld_reason": self.withheld_reason},
                "has_focus_map": self.focus512 is not None, "seconds": round(self.seconds, 2)}


class Pipeline:
    def __init__(self, cls_model: str = "efficientnet_b0") -> None:
        model_dir = ROOT / "models" / "classification" / cls_model
        out_dir = ROOT / "outputs" / "classification" / cls_model
        self.cal = json.loads((model_dir / "calibration.json").read_text(encoding="utf-8"))
        self.seg_cfg = json.loads((ROOT / "models" / "inference_config.json").read_text(encoding="utf-8"))["segmentation"]
        ckpt = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)
        summary = out_dir / "summary.json"
        runtime = json.loads(summary.read_text(encoding="utf-8")).get("runtime", CLS_RUNTIME) if summary.exists() else CLS_RUNTIME
        self.cls = build_model(cls_model, pretrained=False)
        self.cls.load_state_dict(ckpt["model_state"])
        apply_runtime(self.cls, runtime)
        self.cls.eval()
        self.seg, _ = load_segmenter()
        self.seg_threshold = float(self.seg_cfg["probability_threshold"])

    # ---- building blocks
    @torch.no_grad()
    def classify(self, x: torch.Tensor) -> np.ndarray:
        return torch.softmax(self.cls(x).float(), dim=1)[0].double().numpy()

    @torch.no_grad()
    def segment(self, x: torch.Tensor) -> np.ndarray:
        return torch.sigmoid(tr.forward(self.seg, x, tr.RUNTIME))[0, 0].float().numpy()

    def focus_map(self, x: torch.Tensor, target: int) -> np.ndarray:
        """Coarse Grad-CAM (last convolutional block) of the given class, scaled to [0, 1] at display size."""
        store = {}

        def hook(module, inputs, output):
            store["a"] = output
            output.register_hook(lambda grad: store.__setitem__("g", grad))

        handle = self.cls.cam_layer.register_forward_hook(hook)
        try:
            self.cls.eval()
            self.cls.zero_grad(set_to_none=True)
            with torch.enable_grad():
                self.cls(x)[0, target].backward()
            a, g = store["a"].detach(), store["g"]
            cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(DISPLAY_SIZE, DISPLAY_SIZE), mode="bilinear", align_corners=False)[0, 0]
            return (cam / cam.max().clamp_min(1e-8)).numpy().astype(np.float32)
        finally:
            handle.remove()

    # ---- the full decision
    def analyse(self, source, force_segmentation: bool = False, include_focus: bool = False) -> Result:
        started = time.perf_counter()
        res = Result()
        try:
            image = open_image(source)
        except InputError as exc:
            res.errors = [{"code": "unreadable", "message": str(exc)}]
            res.seconds = time.perf_counter() - started
            return res
        res.errors, res.warnings, res.facts = inspect(image)
        if res.errors:
            res.seconds = time.perf_counter() - started
            return res
        gray = image.convert("L")

        res.raw_probs = self.classify(cls_input(gray))
        p = temper(res.raw_probs[None, :].copy(), self.cal["temperature"])
        p = p / p.sum(axis=1, keepdims=True)
        pred_idx, inconclusive = decide(p, self.cal["threshold_general"], self.cal["threshold_notumor"])
        pred, unsure = int(pred_idx[0]), bool(inconclusive[0])
        scores = {c: float(p[0, i]) for i, c in enumerate(CLASSES)}
        top = int(p[0].argmax())
        if unsure:
            res.status = "inconclusive"
            res.debug_scores = scores
            res.inconclusive_reason = ("tumor_not_excluded" if top == NO_TUMOR_INDEX and p[0, top] >= self.cal["threshold_general"]
                                       else "low_confidence")
        else:
            res.answered, res.label, res.confidence, res.scores = True, CLASSES[pred], float(p[0, pred]), scores
            res.status = "no_tumor" if pred == NO_TUMOR_INDEX else "tumor_type_only"

        if res.status == "tumor_type_only" or force_segmentation:
            probs = self.segment(seg_input(gray))
            res.seg_ran, res.probs240 = True, probs
            mask = probs >= self.seg_threshold
            res.area_fraction = float(mask.mean())
            res.certainty = float(probs[mask].mean()) if mask.any() else None
            if res.certainty is None or res.area_fraction < self.seg_cfg["min_area_fraction"]:
                res.withheld_reason = "no_region"
            elif res.certainty < self.seg_cfg["show_threshold"]:
                res.withheld_reason = "low_certainty"
            else:
                res.band = "high" if res.certainty >= self.seg_cfg["high_threshold"] else "moderate"
            if res.status == "tumor_type_only" and res.withheld_reason is None:
                res.status, res.outline_shown = "tumor_outlined", True
                prob512 = F.interpolate(torch.from_numpy(probs)[None, None], size=(DISPLAY_SIZE, DISPLAY_SIZE),
                                        mode="bilinear", align_corners=False)[0, 0].numpy()
                res.prob512, res.mask512 = prob512.astype(np.float32), prob512 >= self.seg_threshold
        res.display = np.asarray(to_display(gray))
        if include_focus and res.answered and res.status != "no_tumor":
            res.focus512 = self.focus_map(cls_input(gray), pred)
        res.seconds = time.perf_counter() - started
        return res