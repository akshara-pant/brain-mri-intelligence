"""Transparent PNG layers for the interactive image viewer (web UI only). The browser stacks them over the scan, so the colours are identical to the report figures.

    layers(assessment) -> {"base": png, "heat": png, "outline": png, "shade": png, "likelihood": png}   (only the layers that exist for the case)
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from src.inference.assessment import Assessment
from src.inference.render import INFERNO, JET, outline_pixels

GREEN, ORANGE = (46, 230, 99), (255, 120, 40)


def _png(array: np.ndarray, mode: str) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode=mode).save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def _rgba(rgb: np.ndarray, alpha: np.ndarray) -> bytes:
    out = np.zeros(alpha.shape + (4,), np.uint8)
    out[..., :3] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    out[..., 3] = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    return _png(out, "RGBA")


def layers(a: Assessment) -> dict:
    out = {"base": _png(a.display, "L")}
    cam = np.clip(a.focus512, 0, 1)
    out["heat"] = _rgba(JET(cam)[..., :3], cam)
    if a.mask512 is not None:
        mask = a.mask512
        rgb = np.zeros(mask.shape + (3,), np.float32)
        rgb[outline_pixels(mask)] = np.array(GREEN) / 255
        out["outline"] = _rgba(rgb, outline_pixels(mask).astype(np.float32))
        rgb = np.zeros(mask.shape + (3,), np.float32)
        rgb[mask] = np.array(ORANGE) / 255
        out["shade"] = _rgba(rgb, mask.astype(np.float32))
    if a.prob512 is not None:
        p = np.clip(a.prob512, 0, 1)
        out["likelihood"] = _rgba(INFERNO(p)[..., :3], np.clip((p - 0.1) / 0.9, 0, 1))
    return out
