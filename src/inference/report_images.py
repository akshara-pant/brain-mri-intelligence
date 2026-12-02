"""The three annotated figures of the report (PNG bytes, identical size so they line up on the page).

  input_panel          Figure 1: the submitted slice
  classification_panel Figure 2: Grad-CAM heatmap of the predicted class; class and confidence in the banner; colour bar with meaning
  localisation_panel   Figure 3: tumour localisation (outline + shaded area) with its mean localisation probability in the banner;
                       likelihood colour map when no distinct region was marked; "not applicable" when no tumour was identified
A red banner with a "!" marks a low-confidence / low-probability figure.
Text sizes are chosen for the printed size (about 5.7 cm wide): the smallest text is ~6.5 pt on paper.
"""
from __future__ import annotations

import io

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from src.inference.assessment import NAMES, Assessment, pct
from src.inference.render import INFERNO, JET, outline_pixels

W, BANNER_H, FOOT_H = 512, 98, 112
HEIGHT = BANNER_H + W + FOOT_H
NAVY, RED, GREY, LIGHT, WHITE = (31, 58, 95), (179, 38, 30), (91, 100, 112), (200, 207, 216), (255, 255, 255)
GREEN, ORANGE = (46, 230, 99), (255, 120, 40)
Draw = ImageDraw.ImageDraw


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def _fit(draw: Draw, text: str, size: int, bold: bool, max_width: float) -> ImageFont.FreeTypeFont:
    while size > 12 and draw.textlength(text, font=_font(size, bold)) > max_width:
        size -= 1
    return _font(size, bold)


def _canvas(label: str, main: str, right: str, flag: bool, image: np.ndarray) -> tuple[Image.Image, Draw]:
    canvas = Image.new("RGB", (W, HEIGHT), WHITE)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, BANNER_H), fill=RED if flag else NAVY)
    x = 16
    if flag:
        draw.ellipse((14, 25, 66, 77), fill=WHITE)
        draw.text((40, 52), "!", font=_font(40, True), fill=RED, anchor="mm")
        x = 80
    label_font = _font(18)
    draw.text((x, 24), label, font=label_font, fill=(214, 222, 234), anchor="lm")
    if right:
        room = W - 16 - (x + draw.textlength(label, font=label_font) + 14)
        draw.text((W - 16, 24), right, font=_fit(draw, right, 24, True, room), fill=WHITE, anchor="rm")
    draw.text((x, 66), main, font=_fit(draw, main, 40, True, W - 16 - x), fill=WHITE, anchor="lm")
    canvas.paste(Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)), (0, BANNER_H))
    draw.line((0, BANNER_H + W, W, BANNER_H + W), fill=LIGHT)
    return canvas, draw


def _png(canvas: Image.Image) -> bytes:
    buffer = io.BytesIO()
    canvas.save(buffer, "PNG")
    return buffer.getvalue()


def _base(a: Assessment) -> np.ndarray:
    return np.repeat((a.display.astype(np.float32) / 255)[..., None], 3, axis=2)


def _colour_footer(canvas: Image.Image, draw: Draw, cmap, left: str, right: str, caption: str) -> None:
    y0 = BANNER_H + W
    gradient = cmap(np.repeat(np.linspace(0, 1, W - 72)[None, :], 28, axis=0))[..., :3]
    canvas.paste(Image.fromarray((gradient * 255).astype(np.uint8)), (36, y0 + 14))
    draw.rectangle((36, y0 + 14, W - 37, y0 + 42), outline=GREY)
    font = _font(22)
    draw.text((36, y0 + 50), left, font=font, fill=GREY, anchor="la")
    draw.text((W - 36, y0 + 50), right, font=font, fill=GREY, anchor="ra")
    draw.text((W / 2, y0 + 94), caption, font=_fit(draw, caption, 21, False, W - 24), fill=GREY, anchor="mm")


def _text_footer(draw: Draw, lines: list[str]) -> None:
    y0 = BANNER_H + W
    for i, line in enumerate(lines):
        draw.text((W / 2, y0 + 38 + 38 * i), line, font=_fit(draw, line, 22, False, W - 24), fill=GREY, anchor="mm")


def input_panel(a: Assessment) -> bytes:
    canvas, draw = _canvas("INPUT", "MRI slice", "Original image", False, _base(a))
    _text_footer(draw, ["Image as submitted,", "resized to 512 x 512 pixels"])
    return _png(canvas)


def classification_panel(a: Assessment) -> bytes:
    cam = a.focus512
    weight = 0.5 * cam[..., None]
    image = _base(a) * (1 - weight) + JET(cam)[..., :3] * weight
    canvas, draw = _canvas("CLASSIFICATION", NAMES[a.label], f"Confidence {pct(a.confidence)}", a.class_low, image)
    _colour_footer(canvas, draw, JET, "Low influence", "High influence", "Influence on the classification")
    return _png(canvas)


def localisation_panel(a: Assessment) -> bytes:
    base = _base(a)
    y0 = BANNER_H + W
    if a.seg_state == "marked":
        mask = a.mask512
        alpha = 0.30 * mask[..., None]
        image = base * (1 - alpha) + (np.array(ORANGE) / 255) * alpha
        image[outline_pixels(mask)] = np.array(GREEN) / 255
        canvas, draw = _canvas("TUMOUR LOCALISATION", "Tumour marked", f"Mean prob. {pct(a.seg_certainty)}", a.seg_low, image)
        draw.line((36, y0 + 22, 84, y0 + 22), fill=GREEN, width=6)
        draw.text((98, y0 + 22), "Marked tumour region", font=_font(22), fill=GREY, anchor="lm")
        for y, line in ((y0 + 58, f"Mean localisation probability: {pct(a.seg_certainty)}"), (y0 + 92, f"Approx. {100 * a.area_fraction:.1f}% of the slice")):
            draw.text((W / 2, y), line, font=_fit(draw, line, 22, False, W - 24), fill=GREY, anchor="mm")
        return _png(canvas)
    if a.seg_state == "no_region":
        p = np.clip(a.prob512, 0, 1)
        alpha = (np.clip((p - 0.1) / 0.9, 0, 1) * 0.7)[..., None]
        image = base * (1 - alpha) + INFERNO(p)[..., :3] * alpha
        canvas, draw = _canvas("TUMOUR LOCALISATION", "No distinct region", f"Peak prob. {pct(a.peak)}", True, image)
        _colour_footer(canvas, draw, INFERNO, "Unlikely", "Very likely", "Likelihood of tumour at each location")
        return _png(canvas)
    image = 0.25 * base + 0.75
    canvas, draw = _canvas("TUMOUR LOCALISATION", "Not applicable", "", False, image)
    draw.text((W / 2, BANNER_H + W / 2 - 22), "Not applicable", font=_font(40, True), fill=GREY, anchor="mm")
    draw.text((W / 2, BANNER_H + W / 2 + 30), "No tumour identified", font=_font(28), fill=GREY, anchor="mm")
    _text_footer(draw, ["Localisation is performed only", "when a tumour is identified"])
    return _png(canvas)


def render_panels(a: Assessment) -> list[bytes]:
    return [input_panel(a), classification_panel(a), localisation_panel(a)]
