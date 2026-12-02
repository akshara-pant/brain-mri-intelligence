"""Evaluate the final segmentation model (U-Net++, resnet18 encoder).

    python -m src.segmentation.evaluate_unetpp
    python -m src.segmentation.evaluate_unetpp --again    # recompute; recorded as a REPEAT, not a clean test result

Order of events:
  1. Load models/segmentation/unetpp_resnet18/best.pt and score the VALIDATION split.
  2. Choose the probability threshold on validation (mean per-image Dice; ties go to the value nearest 0.5).
  3. Score the TEST split once at that threshold. A lock file (metrics_test.json) prevents accidental repeats.
Everything is computed at 240 x 240 (the training/validation resolution). HD95 is in pixels at that resolution,
not millimetres (the dataset has no pixel spacing).
Outputs in outputs/segmentation/evaluation_unetpp/: metrics_test.json, test_per_image.csv, threshold_validation.csv,
threshold_sweep.png, dice_distribution.png, dice_vs_tumor_size.png, gallery_worst.png, gallery_random.png.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from tqdm import tqdm

from src.data.segmentation_dataset import BrainMRISegmentationDataset
from src.segmentation import train_unetpp as tr
from src.segmentation import unetpp

EVAL_DIR = unetpp.ROOT / "outputs" / "segmentation" / "evaluation_unetpp"
LOCK_PATH = EVAL_DIR / "metrics_test.json"
FIRST_PATH = EVAL_DIR / "metrics_test_first.json"
TRAIN_SUMMARY = tr.OUT_DIR / "summary.json"
THRESHOLDS = np.round(np.arange(0.30, 0.701, 0.05), 2)
N_BOOT = 1000
SEED = 42
FILENAME_PATTERN = re.compile(r"_(?P<cls>gl|me|pi)_(?P<plane>ax|co|sa)_")


# ----------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_split(model, dataset, desc: str) -> dict:
    """Probabilities, ground truth and 8-bit images at 240 x 240, in dataset order."""
    model.eval()
    loader = tr.make_loader(dataset, tr.EVAL_BATCH_SIZE, shuffle=False, workers=0)
    probs, gts, images = [], [], []
    bar = tr.make_bar(loader, desc)
    start, seen = time.perf_counter(), 0
    for x, y in bar:
        x, y = tr.prepare(x, y)
        logits = tr.forward(model, x, tr.RUNTIME)
        probs.append(torch.sigmoid(logits)[:, 0].float().numpy())
        gts.append(y[:, 0].numpy() > 0.5)
        images.append((x[:, 0] * 255).round().clamp(0, 255).to(torch.uint8).numpy())
        seen += len(y)
        bar.set_postfix(img_s=f"{seen / (time.perf_counter() - start):.1f}")
    return {"probs": np.concatenate(probs), "gts": np.concatenate(gts), "images": np.concatenate(images)}


# ----------------------------------------------------------------------------- metrics
def per_image_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred, gt: boolean arrays (N, H, W)."""
    tp = (pred & gt).sum(axis=(1, 2)).astype(np.float64)
    fp = (pred & ~gt).sum(axis=(1, 2)).astype(np.float64)
    fn = (~pred & gt).sum(axis=(1, 2)).astype(np.float64)
    return {"dice": 2 * tp / np.maximum(2 * tp + fp + fn, 1), "iou": tp / np.maximum(tp + fp + fn, 1),
            "precision": tp / np.maximum(tp + fp, 1), "recall": tp / np.maximum(tp + fn, 1)}


def surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~binary_erosion(mask)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """95th percentile of the symmetric boundary distance, in pixels. NaN if either mask is empty."""
    if not pred.any() or not gt.any():
        return float("nan")
    surface_pred, surface_gt = surface(pred), surface(gt)
    to_gt = distance_transform_edt(~surface_gt)
    to_pred = distance_transform_edt(~surface_pred)
    return float(np.percentile(np.concatenate([to_gt[surface_pred], to_pred[surface_gt]]), 95))


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def group_table(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for key, g in frame.groupby(by, observed=True):
        lo, hi = bootstrap_ci(g["dice"].to_numpy())
        rows.append({by: str(key), "images": len(g), "Dice": g["dice"].mean(), "Dice CI low": lo, "Dice CI high": hi,
                     "median Dice": g["dice"].median(), "IoU": g["iou"].mean(), "precision": g["precision"].mean(),
                     "recall": g["recall"].mean(), "empty predictions": int(g["empty_pred"].sum())})
    return pd.DataFrame(rows).set_index(by)


def show(table: pd.DataFrame) -> str:
    shown = table.copy()
    shown["Dice 95% CI"] = [f"{lo:.3f}-{hi:.3f}" for lo, hi in zip(shown.pop("Dice CI low"), shown.pop("Dice CI high"))]
    cols = ["images", "Dice", "Dice 95% CI", "median Dice", "IoU", "precision", "recall", "empty predictions"]
    return shown[cols].round(3).to_string()


def metadata(dataset: BrainMRISegmentationDataset) -> pd.DataFrame:
    frame = dataset.df[["filename", "class_code", "annotation_review_priority"]].copy().reset_index(drop=True)
    parsed = frame["filename"].str.extract(FILENAME_PATTERN)
    frame["plane"] = parsed["plane"].fillna("unknown")
    mismatch = int(((parsed["cls"] != frame["class_code"]) & parsed["cls"].notna()).sum())
    unmatched = int(parsed["cls"].isna().sum())
    if mismatch or unmatched:
        print(f"WARNING: {unmatched} filenames did not match the class/plane pattern, {mismatch} disagree with class_code.")
    return frame


# ----------------------------------------------------------------------------- plots
def gallery(indices, data: dict, pred: np.ndarray, meta: pd.DataFrame, scores: dict, title: str, path) -> None:
    columns = 4
    rows = math.ceil(len(indices) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, indices):
        ax.imshow(data["images"][i], cmap="gray", vmin=0, vmax=255)
        if data["gts"][i].any():
            ax.contour(data["gts"][i].astype(float), levels=[0.5], colors="lime", linewidths=1.0)
        if pred[i].any():
            ax.contour(pred[i].astype(float), levels=[0.5], colors="red", linewidths=1.0)
        ax.set_title(f"{meta.loc[i, 'class_code']}/{meta.loc[i, 'plane']}  Dice {scores['dice'][i]:.2f}", fontsize=9)
    fig.suptitle(f"{title}  (green: ground truth, red: prediction)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_distribution(frame: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].hist(frame["dice"], bins=20, range=(0, 1), color="tab:blue", edgecolor="white")
    axes[0].axvline(frame["dice"].mean(), color="tab:red", label=f"mean {frame['dice'].mean():.3f}")
    axes[0].axvline(frame["dice"].median(), color="tab:green", linestyle="--", label=f"median {frame['dice'].median():.3f}")
    axes[0].set_xlabel("per-image Dice")
    axes[0].set_ylabel("images")
    axes[0].set_title("Dice distribution (test)")
    axes[0].legend()
    for ax, col in ((axes[1], "class_code"), (axes[2], "plane")):
        keys = sorted(frame[col].unique())
        ax.boxplot([frame.loc[frame[col] == k, "dice"] for k in keys], labels=keys)
        ax.set_title(f"Dice by {col.replace('_code', '')}")
        ax.set_ylabel("per-image Dice")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_size(frame: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    for cls, g in frame.groupby("class_code"):
        ax.scatter(100 * g["true_area"], g["dice"], s=14, alpha=0.6, label=cls)
    ax.set_xscale("log")
    ax.set_xlabel("true tumor area (% of image, log scale)")
    ax.set_ylabel("per-image Dice")
    ax.set_title("Dice vs tumor size (test)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the U-Net++ segmentation model")
    parser.add_argument("--again", action="store_true", help="recompute the test evaluation (recorded as a repeat)")
    cli = parser.parse_args()
    if not tr.BEST_PATH.exists():
        raise SystemExit(f"{tr.BEST_PATH} not found. Train the model first.")
    if LOCK_PATH.exists() and not cli.again:
        raise SystemExit(f"The test split was already evaluated ({LOCK_PATH}). Use --again to recompute; "
                         "that result is recorded as a repeat, not a clean test result.")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    if TRAIN_SUMMARY.exists():
        tr.RUNTIME.update(json.loads(TRAIN_SUMMARY.read_text(encoding="utf-8")).get("runtime", {}))
    torch.set_num_threads(tr.RUNTIME["threads"])
    ckpt = torch.load(tr.BEST_PATH, map_location="cpu", weights_only=True)
    if ckpt["spec"] != tr.SPEC or ckpt["img_size"] != tr.IMG_SIZE:
        raise SystemExit("best.pt does not match the model settings in train_unetpp.py.")
    model = tr.build(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"\nModel: U-Net++ ({tr.ENCODER_NAME}), best epoch {ckpt['epoch']}, checkpoint chosen on validation "
          f"Dice {ckpt['val_dice']:.4f}. Images at {tr.IMG_SIZE} x {tr.IMG_SIZE}.")

    # ---- 1-2. validation and threshold
    print("\n=== Threshold chosen on VALIDATION ===")
    val_ds = BrainMRISegmentationDataset(split="validation", augment=False)
    val = predict_split(model, val_ds, "validation")
    val_valid = val["gts"].any(axis=(1, 2))
    sweep = []
    for t in THRESHOLDS:
        s = per_image_scores(val["probs"][val_valid] >= t, val["gts"][val_valid])
        sweep.append({"threshold": float(t), "mean Dice": float(s["dice"].mean()), "mean IoU": float(s["iou"].mean()),
                      "precision": float(s["precision"].mean()), "recall": float(s["recall"].mean())})
    sweep_df = pd.DataFrame(sweep)
    best_dice = sweep_df["mean Dice"].max()
    near_best = sweep_df[sweep_df["mean Dice"] >= best_dice - 1e-4]
    tau = float(near_best.iloc[(near_best["threshold"] - 0.5).abs().argmin()]["threshold"])
    print(sweep_df.round(4).to_string(index=False))
    print(f"Chosen threshold: {tau:.2f} (validation mean Dice {sweep_df.loc[sweep_df['threshold'] == tau, 'mean Dice'].iloc[0]:.4f}; "
          f"{int((~val_valid).sum())} validation masks vanish at {tr.IMG_SIZE} px and are excluded)")
    sweep_df.to_csv(EVAL_DIR / "threshold_validation.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(sweep_df["threshold"], sweep_df["mean Dice"], marker="o")
    ax.axvline(tau, color="grey", linestyle="--", label=f"chosen {tau:.2f}")
    ax.set_xlabel("probability threshold")
    ax.set_ylabel("validation mean Dice")
    ax.set_title("threshold chosen on validation")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "threshold_sweep.png", dpi=110)
    plt.close(fig)

    # ---- 3. test, scored once
    print("\n=== TEST split (scored once at the threshold above) ===")
    test_ds = BrainMRISegmentationDataset(split="test", augment=False)
    test = predict_split(model, test_ds, "test")
    meta = metadata(test_ds)
    pred = test["probs"] >= tau
    valid = test["gts"].any(axis=(1, 2))
    excluded = int((~valid).sum())
    scores = per_image_scores(pred, test["gts"])
    boundary = np.array([hd95(pred[i], test["gts"][i]) for i in tqdm(range(len(pred)), desc="HD95", leave=False)])
    pixels = float(test["gts"][0].size)
    frame = meta.copy()
    frame["true_area"] = test["gts"].sum(axis=(1, 2)) / pixels
    frame["pred_area"] = pred.sum(axis=(1, 2)) / pixels
    for name, values in scores.items():
        frame[name] = values
    frame["hd95_px"] = boundary
    frame["empty_pred"] = ~pred.any(axis=(1, 2))
    frame.to_csv(EVAL_DIR / "test_per_image.csv", index=False)
    evaluated = frame[valid].reset_index(drop=True)
    print(f"Test images: {len(frame)}; evaluated {len(evaluated)} ({excluded} masks vanish at {tr.IMG_SIZE} px and are excluded)")

    headline = {}
    print("\nHeadline (mean per image, bootstrap 95% CI over images):")
    rows = []
    for name, label in (("dice", "Dice"), ("iou", "IoU"), ("precision", "precision"), ("recall", "recall")):
        lo, hi = bootstrap_ci(evaluated[name].to_numpy())
        headline[label] = {"mean": float(evaluated[name].mean()), "ci_low": lo, "ci_high": hi,
                           "median": float(evaluated[name].median())}
        rows.append({"metric": label, "mean": evaluated[name].mean(), "95% CI": f"{lo:.3f}-{hi:.3f}",
                     "median": evaluated[name].median()})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    hd_valid = evaluated["hd95_px"].dropna()
    hd = {"median_px": float(hd_valid.median()), "mean_px": float(hd_valid.mean()), "n": int(len(hd_valid)),
          "excluded_empty_prediction": int(len(evaluated) - len(hd_valid))}
    print(f"HD95 (pixels at {tr.IMG_SIZE} px, not mm): median {hd['median_px']:.1f}, mean {hd['mean_px']:.1f} "
          f"({hd['n']} images; {hd['excluded_empty_prediction']} with an empty prediction excluded)")
    print(f"Images with an empty prediction: {int(evaluated['empty_pred'].sum())} of {len(evaluated)}; "
          f"predicted tumor area {100 * evaluated['pred_area'].mean():.2f}% vs true {100 * evaluated['true_area'].mean():.2f}%")

    evaluated["tumor size"] = pd.qcut(evaluated["true_area"], 3, labels=["small", "medium", "large"])
    edges = evaluated.groupby("tumor size", observed=True)["true_area"].agg(["min", "max"]) * 100
    subgroups = {}
    for by, title in (("class_code", "By tumor class"), ("plane", "By plane (from the filename)"),
                      ("tumor size", "By tumor size (tertiles of true area)"),
                      ("annotation_review_priority", "By annotation review priority")):
        table = group_table(evaluated, by)
        subgroups[by] = table.reset_index().to_dict(orient="records")
        print(f"\n{title}:")
        print(show(table))
    print("\nTumor-size tertile ranges (% of image): " +
          ", ".join(f"{k}: {r['min']:.2f}-{r['max']:.2f}" for k, r in edges.iterrows()))

    plot_distribution(evaluated, EVAL_DIR / "dice_distribution.png")
    plot_size(evaluated, EVAL_DIR / "dice_vs_tumor_size.png")
    order = np.argsort(np.where(valid, scores["dice"], np.inf))
    worst = [int(i) for i in order[:12]]
    random_idx = [int(i) for i in np.random.default_rng(SEED).choice(np.flatnonzero(valid), size=12, replace=False)]
    gallery(worst, test, pred, meta, scores, "12 lowest-Dice test images", EVAL_DIR / "gallery_worst.png")
    gallery(random_idx, test, pred, meta, scores, "12 random test images (not selected)", EVAL_DIR / "gallery_random.png")

    if cli.again and LOCK_PATH.exists() and not FIRST_PATH.exists():
        shutil.copy2(LOCK_PATH, FIRST_PATH)
    LOCK_PATH.write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "repeat_evaluation": bool(cli.again),
        "model": {"spec": tr.SPEC, "best_epoch": int(ckpt["epoch"]), "validation_dice_at_selection": ckpt["val_dice"]},
        "threshold": {"value": tau, "chosen_on": "validation", "sweep": sweep},
        "image_size": tr.IMG_SIZE, "test_images": int(len(frame)), "evaluated": int(len(evaluated)),
        "masks_vanishing_at_resolution": excluded, "headline": headline, "hd95_pixels": hd,
        "empty_predictions": int(evaluated["empty_pred"].sum()), "subgroups": subgroups,
        "notes": ["Image-level split, not patient-level: images from one patient may appear in several splits, "
                  "so scores and intervals are optimistic.",
                  "Bootstrap intervals resample images and ignore dependence between slices of one patient.",
                  "The checkpoint and the threshold were both chosen on the validation split.",
                  "HD95 is in pixels at the evaluation resolution; there is no pixel spacing, so no millimetres.",
                  "Segmentation applies only to scans that contain a tumor; the dataset has no no-tumor masks.",
                  "Single 2D T1-contrast slices; no external validation."]}, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved to {EVAL_DIR}: metrics_test.json, test_per_image.csv, threshold_validation.csv, "
          "threshold_sweep.png, dice_distribution.png, dice_vs_tumor_size.png, gallery_worst.png, gallery_random.png")
    print(f"Time: {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()