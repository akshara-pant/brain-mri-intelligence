"""Grad-CAM for the selected classifier, with a localisation check against the segmentation masks and a comparison of CAM variants.

    python -m src.classification.gradcam                 # efficientnet_b0
    python -m src.classification.gradcam resnet18

Methods compared (all computed from ONE forward/backward pass per batch):
  gradcam_7x7     Grad-CAM on the last block (the original; each heat cell covers ~32 px)
  gradcam_14x14   Grad-CAM on the stride-16 block
  layercam_14x14  LayerCAM (per-pixel positive-gradient weights) on the stride-16 block
  layercam_28x28  LayerCAM on the stride-8 block
  layercam_fused  mean of the two LayerCAMs

1. QUANTITATIVE CHECK on the VALIDATION split: for tumor images with a segmentation mask, the CAM of the TRUE class is compared with the
   tumor mask: peak inside the mask, peak within TOLERANCE_PX of the mask, share of heat energy inside the mask, against chance.
   SELECTION RULE (fixed before looking at results): the method with the highest macro-average (over glioma, meningioma, pituitary) of
   "peak within TOLERANCE_PX"; ties are broken by the macro-average of "peak in tumor". Every class counts equally.
2. ILLUSTRATIONS on the TEST split with the selected method: all misclassified images (CAM of the PREDICTED class) and 4 random
   correct images per class (fixed seed, not selected). No new test metric is computed.
Masks come from outputs/manifests/segmentation_final_manifest.csv (mask_path, mask_threshold).
Outputs in outputs/classification/<model>/gradcam/: pointing_game_validation.csv, summary.json, gradcam_errors.png, gradcam_examples.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation
from tqdm import tqdm

from src.classification.common import RUNTIME, apply_runtime, build_model
from src.classification.dataset import CLASSES, IMG_SIZE, ROOT, load_data

SEG_MANIFEST = ROOT / "outputs" / "manifests" / "segmentation_final_manifest.csv"
INVENTORY = ROOT / "outputs" / "metrics" / "classification_inventory.csv"
TOLERANCE_PX = 16
BATCH = 16
SEED = 42
BASELINE = "gradcam_7x7"
METHODS = ["gradcam_7x7", "gradcam_14x14", "layercam_14x14", "layercam_28x28", "layercam_fused"]
TUMOR_CLASSES = [c for c in CLASSES if c != "no_tumor"]


def block_sizes(model, body) -> dict:
    """Output spatial size of every direct child of `body` for a 224 px input (None when the output is not a 4-D tensor)."""
    sizes, handles = {}, []
    for name, child in body.named_children():
        handles.append(child.register_forward_hook(
            lambda m, i, o, n=name: sizes.__setitem__(n, int(o.shape[-1]) if torch.is_tensor(o) and o.ndim == 4 else None)))
    with torch.no_grad():
        model(torch.zeros(1, 1, IMG_SIZE, IMG_SIZE))
    for handle in handles:
        handle.remove()
    return sizes


def find_stages(model) -> dict:
    """Locate the last block whose output is 14 x 14 and the last whose output is 28 x 28 (for a 224 px input)."""
    body = getattr(model, "backbone", None)
    if body is None:
        raise SystemExit("The model has no .backbone attribute, so intermediate layers cannot be located. Paste src/classification/common.py (class Classifier).")
    model.eval()
    wanted = (IMG_SIZE // 16, IMG_SIZE // 8)
    for _ in range(3):  # descend into the feature extractor if the top level is only a wrapper
        sizes = block_sizes(model, body)
        if all(s in sizes.values() for s in wanted):
            break
        inner = [child for child in body.children() if len(list(child.children())) >= 5]
        if not inner:
            raise SystemExit(f"No backbone block with output size {list(wanted)}; block sizes found: {sizes}")
        body = inner[0]
    else:
        raise SystemExit(f"No backbone block with output size {list(wanted)}; block sizes found: {sizes}")
    picked = {}
    for name, child in body.named_children():
        if sizes.get(name) in wanted:
            picked[sizes[name]] = (name, child)
    return picked


class CamTool:
    """Collects activations and gradients of three layers in one pass and builds all CAM variants."""

    def __init__(self, model) -> None:
        self.model = model
        stages = find_stages(model)
        self.layers = {"7": model.cam_layer, "14": stages[IMG_SIZE // 16][1], "28": stages[IMG_SIZE // 8][1]}
        self.layer_names = {"14": stages[IMG_SIZE // 16][0], "28": stages[IMG_SIZE // 8][0]}
        self.acts, self.grads, self.handles = {}, {}, []
        for key, layer in self.layers.items():
            self.handles.append(layer.register_forward_hook(self._make_hook(key)))

    def _make_hook(self, key):
        def hook(module, inputs, output):
            self.acts[key] = output
            output.register_hook(lambda grad, k=key: self.grads.__setitem__(k, grad))
        return hook

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()

    @staticmethod
    def _grad_cam(act, grad):
        return F.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(dim=1, keepdim=True))

    @staticmethod
    def _layer_cam(act, grad):
        return F.relu((F.relu(grad) * act).sum(dim=1, keepdim=True))

    @staticmethod
    def _up(cam, size):
        cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)[:, 0]
        return cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)

    def __call__(self, x: torch.Tensor, target: torch.Tensor) -> tuple[dict, np.ndarray]:
        """x: float (B,1,H,W) in [0,1]; target: class index per image. Returns {method: CAMs (B,H,W) in [0,1]} and class probabilities."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            logits.gather(1, target[:, None]).sum().backward()
        probs = F.softmax(logits.detach().float(), dim=1).numpy()
        size = x.shape[-2:]
        a = {k: v.detach() for k, v in self.acts.items()}
        cams = {
            "gradcam_7x7": self._up(self._grad_cam(a["7"], self.grads["7"]), size),
            "gradcam_14x14": self._up(self._grad_cam(a["14"], self.grads["14"]), size),
            "layercam_14x14": self._up(self._layer_cam(a["14"], self.grads["14"]), size),
            "layercam_28x28": self._up(self._layer_cam(a["28"], self.grads["28"]), size),
        }
        fused = cams["layercam_14x14"] + cams["layercam_28x28"]
        cams["layercam_fused"] = fused / fused.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        return {k: v.numpy() for k, v in cams.items()}, probs


def resolve(path_value) -> Path:
    path = Path(str(path_value).replace("\\", "/"))
    return path if path.is_absolute() else ROOT / path


def load_masks(names) -> dict:
    seg = pd.read_csv(SEG_MANIFEST, usecols=["filename", "mask_path", "mask_threshold"])
    seg = seg[seg["filename"].isin(set(names))].drop_duplicates("filename")
    masks = {}
    for filename, path, threshold in zip(seg["filename"], seg["mask_path"], seg["mask_threshold"]):
        raw = np.asarray(Image.open(resolve(path)).convert("L")) > threshold
        small = Image.fromarray((raw * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        masks[filename] = np.asarray(small) > 127
    return masks


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    heat = plt.get_cmap("jet")(cam)[..., :3]
    base = np.repeat(image[..., None], 3, axis=2)
    weight = alpha * cam[..., None]
    return (1 - weight) * base + weight * heat


def draw(ax, image_u8: np.ndarray, cam: np.ndarray, mask, title: str) -> None:
    ax.imshow(overlay(image_u8.astype(np.float32) / 255, cam))
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors="lime", linewidths=1.0)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def pointing_game(tool: CamTool, split: dict, masks: dict, sizes: pd.DataFrame) -> pd.DataFrame:
    names, x, y = split["names"], split["x"], split["y"]
    idx = [i for i, n in enumerate(names) if n in masks and masks[n].any()]
    size_of = dict(zip(sizes["filename"], np.where((sizes["width"] == 512) & (sizes["height"] == 512), "512x512", "other size")))
    rows = []
    for start in tqdm(range(0, len(idx), BATCH), desc="validation CAMs", unit="batch"):
        chunk = idx[start:start + BATCH]
        cams, _ = tool(x[chunk].float() / 255, y[chunk])
        for method in METHODS:
            for i, cam in zip(chunk, cams[method]):
                mask = masks[names[i]]
                near = binary_dilation(mask, iterations=TOLERANCE_PX)
                peak = np.unravel_index(int(cam.argmax()), cam.shape)
                total = float(cam.sum())
                rows.append({"method": method, "filename": names[i], "class": CLASSES[int(y[i])], "size_group": size_of.get(names[i], "unknown"),
                             "peak_in_tumor": bool(mask[peak]), "peak_near_tumor": bool(near[peak]),
                             "energy_in_tumor": float(cam[mask].sum() / total) if total > 0 else float("nan"),
                             "tumor_area": float(mask.mean()), "near_area": float(near.mean())})
    return pd.DataFrame(rows)


def method_table(frame: pd.DataFrame, column: str, how: str) -> pd.DataFrame:
    table = frame.pivot_table(index="method", columns="class", values=column, aggfunc=how).reindex(METHODS)
    table["macro"] = table[TUMOR_CLASSES].mean(axis=1)
    return table[TUMOR_CLASSES + ["macro"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM variants and localisation check")
    parser.add_argument("model", nargs="?", default="efficientnet_b0")
    arch = parser.parse_args().model
    out_dir, model_dir = ROOT / "outputs" / "classification" / arch, ROOT / "models" / "classification" / arch
    pred_path = out_dir / "test_predictions.csv"
    if not (model_dir / "best.pt").exists() or not pred_path.exists():
        raise SystemExit("Needs best.pt and test_predictions.csv. Train and evaluate the model first.")
    ckpt = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=True)
    summary_path = out_dir / "summary.json"
    runtime = json.loads(summary_path.read_text(encoding="utf-8")).get("runtime", RUNTIME) if summary_path.exists() else RUNTIME
    model = build_model(arch, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    apply_runtime(model, runtime)
    tool = CamTool(model)
    data, _ = load_data(("validation", "test"))
    sizes = pd.read_csv(INVENTORY, usecols=["filename", "width", "height"])
    gc_dir = out_dir / "gradcam"
    gc_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== CAM comparison: {arch} ===")
    print(f"Layers used: 7x7 = model.cam_layer, 14x14 = backbone block '{tool.layer_names['14']}', 28x28 = backbone block '{tool.layer_names['28']}'")
    print("\n1. Localisation check on VALIDATION tumor images with masks (true-class CAM)")
    val = data["validation"]
    masks = load_masks(val["names"])
    frame = pointing_game(tool, val, masks, sizes)
    frame.to_csv(gc_dir / "pointing_game_validation.csv", index=False)
    per_class = frame[frame["method"] == BASELINE]
    print(f"Images evaluated: {per_class.shape[0]} validation tumor images that have a mask")
    chance = per_class.groupby("class")[["tumor_area", "near_area"]].mean().reindex(TUMOR_CLASSES)
    print("\nChance (a peak placed at random): inside the tumor / within tolerance")
    print(chance.rename(columns={"tumor_area": "inside", "near_area": f"within {TOLERANCE_PX}px"}).round(3).to_string())

    within = method_table(frame, "peak_near_tumor", "mean")
    inside = method_table(frame, "peak_in_tumor", "mean")
    energy = method_table(frame, "energy_in_tumor", "median")
    print(f"\nPeak within {TOLERANCE_PX}px of the tumor (higher is better; SELECTION metric = macro):")
    print(within.round(3).to_string())
    print("\nPeak inside the tumor:")
    print(inside.round(3).to_string())
    print("\nMedian share of heat energy inside the tumor:")
    print(energy.round(3).to_string())

    ranking = pd.DataFrame({"within": within["macro"], "inside": inside["macro"]}).sort_values(["within", "inside"], ascending=False)
    selected = str(ranking.index[0])
    print(f"\nSelected by the fixed rule: {selected}" + ("  (same as the original Grad-CAM)" if selected == BASELINE else ""))
    chosen = frame[frame["method"] == selected]
    table = chosen.groupby("size_group").agg(images=("filename", "size"), inside=("peak_in_tumor", "mean"), within=("peak_near_tumor", "mean"))
    print("\nselected method by original image size:")
    print(table.round(3).to_string())

    print("\n2. Illustrations on the TEST split with the selected method")
    test = data["test"]
    test_pred = pd.read_csv(pred_path)
    position = {n: i for i, n in enumerate(test["names"])}
    wrong = test_pred[test_pred["true"] != test_pred["pred"]]
    rng = np.random.default_rng(SEED)
    right = test_pred[test_pred["true"] == test_pred["pred"]]
    examples = {c: list(rng.choice(right[right["true"] == c]["filename"].to_numpy(), size=4, replace=False)) for c in CLASSES}
    test_masks = load_masks(list(wrong["filename"]) + [f for fs in examples.values() for f in fs])

    def cams_for(filenames, targets):
        ids = [position[f] for f in filenames]
        cams, _ = tool(test["x"][ids].float() / 255, torch.tensor(targets, dtype=torch.long))
        return ids, cams[selected]

    if len(wrong):
        ids, cams = cams_for(wrong["filename"].tolist(), [CLASSES.index(p) for p in wrong["pred"]])
        columns = 3
        rows = int(np.ceil(len(ids) / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 4.6 * rows))
        axes = np.atleast_1d(axes).ravel()
        for ax in axes:
            ax.axis("off")
        for ax, i, cam, (_, r) in zip(axes, ids, cams, wrong.iterrows()):
            confidence = r["calibrated_confidence"] if "calibrated_confidence" in r else r["confidence"]
            draw(ax, test["x"][i, 0].numpy(), cam, test_masks.get(r["filename"]),
                 f"true {r['true']} -> predicted {r['pred']} ({confidence:.2f})\n{r['filename'].replace('brisc2025_', '').replace('_t1.jpg', '')}")
        fig.suptitle(f"{len(ids)} test errors: heat = {selected} of the PREDICTED class, green = annotated tumor", fontsize=11)
        fig.tight_layout()
        fig.savefig(gc_dir / "gradcam_errors.png", dpi=110)
        plt.close(fig)

    fig, axes = plt.subplots(len(CLASSES), 4, figsize=(14, 3.6 * len(CLASSES)))
    for r, cls in enumerate(CLASSES):
        ids, cams = cams_for(examples[cls], [CLASSES.index(cls)] * 4)
        for c, (i, cam, filename) in enumerate(zip(ids, cams, examples[cls])):
            draw(axes[r][c], test["x"][i, 0].numpy(), cam, test_masks.get(filename), f"{cls}: correct\n{filename.replace('brisc2025_', '').replace('_t1.jpg', '')}")
    fig.suptitle(f"4 random correctly classified test images per class (not selected): heat = {selected}, green = annotated tumor", fontsize=11)
    fig.tight_layout()
    fig.savefig(gc_dir / "gradcam_examples.png", dpi=110)
    plt.close(fig)

    (gc_dir / "summary.json").write_text(json.dumps({
        "model": arch, "split_for_numbers": "validation", "images": int(per_class.shape[0]), "tolerance_px": TOLERANCE_PX,
        "selection_rule": "highest macro-average (glioma, meningioma, pituitary) of peak within tolerance; ties by peak inside tumor",
        "selected_method": selected, "baseline_method": BASELINE,
        "layers": {"7x7": "model.cam_layer", "14x14": tool.layer_names["14"], "28x28": tool.layer_names["28"]},
        "peak_within_tolerance": within.round(4).to_dict(orient="index"),
        "peak_inside_tumor": inside.round(4).to_dict(orient="index"),
        "median_energy_in_tumor": energy.round(4).to_dict(orient="index"),
        "chance": chance.round(4).to_dict(orient="index"),
        "notes": ["CAMs are coarse explanation aids, not proof of how the model reasons.",
                  "Numbers come from validation images with a segmentation mask; test images are used only for illustration.",
                  "No-tumor images have no mask and are not part of the localisation check."]}, indent=2, default=float), encoding="utf-8")
    tool.remove()
    print(f"\nSaved to {gc_dir}: gradcam_errors.png, gradcam_examples.png, pointing_game_validation.csv, summary.json")


if __name__ == "__main__":
    main()