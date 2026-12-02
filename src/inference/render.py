"""Image views for the viewer and the PDF report. Input: a pipeline Result. Output: {view_id: PNG bytes}.

Views: original, mask (white tumor on black), outline (green line on the scan), fill (soft colour over the marked area),
likelihood (colour map of the segmenter's per-pixel tumor probability; produced for every tumor-type answer where the
segmenter shows at least some signal, also when the exact outline is withheld), focus (coarse Grad-CAM), both (outline over focus).
Only views whose data exist are returned. colorbar_png() gives the legend strip for the two colour maps.
Display clean-up: specks smaller than 2% of the marked area (and under 30 pixels at 512 px) are removed from the mask/outline views.
"""
from __future__ import annotations

import io

import matplotlib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, label
from scipy.spatial import ConvexHull

JET = matplotlib.colormaps["jet"]
INFERNO = matplotlib.colormaps["inferno"]
OUTLINE_RGB = np.array([46, 230, 99]) / 255
FILL_RGB = np.array([255, 120, 40]) / 255
SEG_THRESHOLD = 0.45
LIKELIHOOD_FLOOR = 0.10      # the likelihood map is shown only if the segmenter's highest probability reaches this
COLORMAPS = {"likelihood": INFERNO, "focus": JET}


def _png(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8)).save(buffer, "PNG")
    return buffer.getvalue()


def outline_pixels(mask: np.ndarray) -> np.ndarray:
    edge = mask & ~binary_erosion(mask, iterations=1)
    return binary_dilation(edge, iterations=1)


def clean_mask(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Removes tiny specks. Returns (cleaned mask, number of separate parts kept)."""
    labelled, count = label(mask)
    if count == 0:
        return mask, 0
    sizes = np.bincount(labelled.ravel())[1:]
    keep = np.flatnonzero(sizes >= max(30, 0.02 * sizes.sum())) + 1
    if len(keep) == 0:
        keep = np.array([int(sizes.argmax()) + 1])
    return np.isin(labelled, keep), int(len(keep))


def describe_mask(mask: np.ndarray) -> dict:
    """Facts about the marked area: number of separate parts and solidity (area / convex-hull area) of the largest part."""
    cleaned, parts = clean_mask(mask)
    solidity = None
    labelled, count = label(cleaned)
    if count:
        largest = labelled == (int(np.bincount(labelled.ravel())[1:].argmax()) + 1)
        points = np.argwhere(largest & ~binary_erosion(largest))
        try:
            solidity = float(min(1.0, largest.sum() / ConvexHull(points).volume))
        except Exception:
            solidity = None
    return {"parts": parts, "solidity": solidity}


def colorbar_png(view: str, width: int = 256, height: int = 14) -> bytes:
    """Horizontal legend strip (low -> high) for the 'likelihood' or 'focus' colour map."""
    gradient = np.repeat(np.linspace(0, 1, width)[None, :], height, axis=0)
    return _png(COLORMAPS[view](gradient)[..., :3])


def _upsample(probs: np.ndarray, size: int = 512) -> np.ndarray:
    return np.asarray(Image.fromarray(probs.astype(np.float32), mode="F").resize((size, size), Image.BILINEAR))


def render_views(result) -> dict:
    views = {}
    if result.display is None:
        return views
    base = np.repeat((result.display.astype(np.float32) / 255)[..., None], 3, axis=2)
    views["original"] = _png(base)
    edge = None
    if result.mask512 is not None:
        mask, _ = clean_mask(result.mask512)
        edge = outline_pixels(mask)
        views["mask"] = _png(np.repeat(mask[..., None].astype(np.float32), 3, axis=2))
        line = base.copy()
        line[edge] = OUTLINE_RGB
        views["outline"] = _png(line)
        alpha = np.where(mask, 0.25 + 0.45 * np.clip((result.prob512 - SEG_THRESHOLD) / (1 - SEG_THRESHOLD), 0, 1), 0)[..., None]
        views["fill"] = _png(base * (1 - alpha) + FILL_RGB * alpha)
    tumor_answer = result.answered and result.label not in (None, "no_tumor")
    if tumor_answer and result.probs240 is not None and float(result.probs240.max()) >= LIKELIHOOD_FLOOR:
        p = np.clip(_upsample(result.probs240), 0, 1)
        alpha = (np.clip((p - 0.1) / 0.9, 0, 1) * 0.7)[..., None]
        views["likelihood"] = _png(base * (1 - alpha) + INFERNO(p)[..., :3] * alpha)
    if result.focus512 is not None:
        cam = result.focus512
        weight = 0.5 * cam[..., None]
        focus = base * (1 - weight) + JET(cam)[..., :3] * weight
        views["focus"] = _png(focus)
        if edge is not None:
            both = focus.copy()
            both[edge] = OUTLINE_RGB
            views["both"] = _png(both)
    return views