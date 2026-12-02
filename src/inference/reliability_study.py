"""Step 1 of the app: reliability study for the segmentation model. VALIDATION split only; the test split is not used.

    python -m src.inference.reliability_study

Questions answered:
  A. Does the "mask certainty" (mean probability inside the predicted mask) predict how well the outline matches the expert outline?
     -> chooses the threshold below which the app withholds the outline, and the High/Moderate bands (rule fixed in advance).
  B. What does the segmenter do on NO-TUMOR scans (it never saw any in training)?
  C. Would disagreement between classifier and segmenter flag classifier errors? (analysis only; not adopted automatically)
  D. Parity check: this script's preprocessing, applied to raw files, should reproduce the validation Dice from training (0.8687).
Outputs: models/inference_config.json, outputs/inference/reliability/{validation_per_image.csv, reliability_study.png}.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm

from src.classification.calibrate import decide, temper
from src.classification.common import auc_ovr
from src.classification.dataset import CLASSES, ROOT, load_manifest
from src.segmentation import train_unetpp as tr

CLS_MODEL = "efficientnet_b0"
SEG_EVAL_LOCK = ROOT / "outputs" / "segmentation" / "evaluation_unetpp" / "metrics_test.json"
SEG_MANIFEST = ROOT / "outputs" / "manifests" / "segmentation_final_manifest.csv"
OUT_DIR = ROOT / "outputs" / "inference" / "reliability"
CONFIG_PATH = ROOT / "models" / "inference_config.json"
REFERENCE_VAL_DICE = 0.8687          # validation mean Dice at threshold 0.45 from the training / evaluation runs
MIN_AREA_SHOW = 0.0005               # policy: smaller predicted regions (under 0.05% of the image) are not outlined
TARGET_MEAN_DICE = 0.90              # rule: smallest certainty threshold whose shown outlines average this Dice ...
MIN_COVERAGE = 0.85                  # ... while still showing at least this share of tumor images
CERT_GRID = np.round(np.arange(0.50, 0.9901, 0.01), 2)
AREA_GRID = [0.0005, 0.001, 0.002, 0.005, 0.01]
BATCH = 16


def resolve(value) -> Path:
    path = Path(str(value).replace("\\", "/"))
    return path if path.is_absolute() else ROOT / path


def segmentation_threshold() -> float:
    if SEG_EVAL_LOCK.exists():
        return float(json.loads(SEG_EVAL_LOCK.read_text(encoding="utf-8"))["threshold"]["value"])  # chosen on validation
    return 0.45


def load_image(path) -> torch.Tensor:
    """Raw file -> 512 x 512 grayscale in [0,1] -> IMG_SIZE (antialiased bilinear), as the segmentation training loader does."""
    image = Image.open(resolve(path)).convert("L")
    if image.size != (512, 512):
        image = image.resize((512, 512), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).float().div_(255)[None, None]
    return F.interpolate(x, size=(tr.IMG_SIZE, tr.IMG_SIZE), mode="bilinear", align_corners=False, antialias=True)[0]


def load_mask(path, threshold) -> np.ndarray:
    raw = np.asarray(Image.open(resolve(path)).convert("L")) > threshold
    image = Image.fromarray((raw * 255).astype(np.uint8))
    if image.size != (512, 512):
        image = image.resize((512, 512), Image.NEAREST)
    m = torch.from_numpy((np.asarray(image) > 127).astype(np.float32))[None, None]
    return (F.interpolate(m, size=(tr.IMG_SIZE, tr.IMG_SIZE), mode="area") >= 0.5)[0, 0].numpy()


def load_segmenter():
    summary = tr.OUT_DIR / "summary.json"
    if summary.exists():
        tr.RUNTIME.update(json.loads(summary.read_text(encoding="utf-8")).get("runtime", {}))
    torch.set_num_threads(tr.RUNTIME["threads"])
    ckpt = torch.load(tr.BEST_PATH, map_location="cpu", weights_only=True)
    if ckpt["spec"] != tr.SPEC or ckpt["img_size"] != tr.IMG_SIZE:
        raise SystemExit("The segmentation checkpoint does not match the settings in train_unetpp.py.")
    model = tr.build(pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def segment(model, paths: list) -> np.ndarray:
    out = []
    for start in tqdm(range(0, len(paths), BATCH), desc="segmenting validation images", ncols=110):
        x = torch.stack([load_image(p) for p in paths[start:start + BATCH]])
        out.append(torch.sigmoid(tr.forward(model, x, tr.RUNTIME))[:, 0].float().numpy())
    return np.concatenate(out)


def dice_of(pred: np.ndarray, gt: np.ndarray) -> float:
    tp, fp, fn = float((pred & gt).sum()), float((pred & ~gt).sum()), float((~pred & gt).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1.0)


def choose_show_threshold(d: pd.DataFrame) -> tuple[float, str, pd.DataFrame]:
    rows = []
    for tau in CERT_GRID:
        shown = (d["certainty"] >= tau) & (d["area"] >= MIN_AREA_SHOW)
        n = int(shown.sum())
        rows.append({"threshold": float(tau), "shown": n, "coverage": n / len(d),
                     "mean_dice_shown": float(d.loc[shown, "dice"].mean()) if n else np.nan,
                     "share_dice_below_0.5_shown": float((d.loc[shown, "dice"] < 0.5).mean()) if n else np.nan,
                     "mean_dice_withheld": float(d.loc[~shown, "dice"].mean()) if n < len(d) else np.nan})
    table = pd.DataFrame(rows)
    eligible = table[table["coverage"] >= MIN_COVERAGE]
    if eligible.empty:
        return float(CERT_GRID[0]), "no threshold keeps the minimum coverage; lowest threshold used", table
    hit = eligible[eligible["mean_dice_shown"] >= TARGET_MEAN_DICE]
    if not hit.empty:
        return float(hit["threshold"].iloc[0]), "smallest threshold whose shown outlines reach the target mean Dice at the minimum coverage", table
    best = eligible["mean_dice_shown"].max()
    return (float(eligible[eligible["mean_dice_shown"] == best]["threshold"].iloc[0]),
            "no threshold reaches the target mean Dice; best mean Dice at the minimum coverage (smallest such threshold)", table)


def band_stats(d: pd.DataFrame, mask: pd.Series) -> dict:
    sub = d[mask]
    return {"images": int(len(sub)), "mean_dice": float(sub["dice"].mean()) if len(sub) else float("nan"),
            "median_dice": float(sub["dice"].median()) if len(sub) else float("nan"),
            "share_dice_below_0.5": float((sub["dice"] < 0.5).mean()) if len(sub) else float("nan")}


def main() -> None:
    started = time.perf_counter()
    manifest = load_manifest()
    val = manifest[manifest["assigned_split"] == "validation"].reset_index(drop=True)
    pred_path = ROOT / "outputs" / "classification" / CLS_MODEL / "val_predictions.csv"
    cal_path = ROOT / "models" / "classification" / CLS_MODEL / "calibration.json"
    for path in (pred_path, cal_path, tr.BEST_PATH, SEG_MANIFEST):
        if not path.exists():
            raise SystemExit(f"{path} not found.")
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    thr = segmentation_threshold()
    print(f"\nValidation images: {len(val)}. Segmentation threshold {thr:.2f} (chosen on validation). The test split is not used.")

    # ---- classifier decisions from the saved validation probabilities
    cls = pd.read_csv(pred_path).set_index("filename").loc[val["filename"]]
    p_cal = temper(cls[[f"p_{c}" for c in CLASSES]].to_numpy(dtype=np.float64), cal["temperature"])
    p_cal /= p_cal.sum(axis=1, keepdims=True)
    pred_idx, inconclusive = decide(p_cal, cal["threshold_general"], cal["threshold_notumor"])

    # ---- segmenter on every validation image
    model, _ = load_segmenter()
    probs = segment(model, val["relative_path"].tolist())
    pred = probs >= thr
    area = pred.mean(axis=(1, 2))
    certainty = np.array([probs[i][pred[i]].mean() if pred[i].any() else np.nan for i in range(len(probs))])
    frame = pd.DataFrame({"filename": val["filename"], "class": val["class"], "tumor": val["class"] != "no_tumor",
                          "cls_pred": [CLASSES[i] for i in pred_idx], "cls_confidence": p_cal.max(axis=1),
                          "cls_answered": ~inconclusive, "area": area, "certainty": certainty, "peak": probs.max(axis=(1, 2))})

    # ---- ground truth for the tumor images that are in the segmentation validation split
    seg = pd.read_csv(SEG_MANIFEST, usecols=["filename", "mask_path", "mask_threshold", "assigned_split"])
    seg = seg[(seg["assigned_split"].astype(str).str.lower().isin(["validation", "val"])) & seg["filename"].isin(set(val["filename"]))]
    gt = {f: load_mask(p, t) for f, p, t in zip(seg["filename"], seg["mask_path"], seg["mask_threshold"])}
    index = {f: i for i, f in enumerate(frame["filename"])}
    frame["has_gt"] = frame["filename"].isin(gt)
    frame["dice"] = np.nan
    for f, mask in gt.items():
        frame.loc[index[f], "dice"] = dice_of(pred[index[f]], mask)
    d = frame[frame["has_gt"]].reset_index(drop=True)

    print(f"\n=== D. Parity with the training pipeline ===\nTumor images with an expert mask: {len(d)}")
    print(f"Mean Dice from raw files with this script: {d['dice'].mean():.4f}; reference from training/evaluation: {REFERENCE_VAL_DICE:.4f}; "
          f"difference {d['dice'].mean() - REFERENCE_VAL_DICE:+.4f}")
    print("PARITY OK (within 0.01)." if abs(d["dice"].mean() - REFERENCE_VAL_DICE) <= 0.01 else
          "WARNING: preprocessing differs from the training loader by more than 0.01 Dice. Do not build the app on this until we find out why.")

    # ---- A. certainty vs Dice
    print("\n=== A. Does mask certainty predict outline quality? ===")
    usable = d["certainty"].notna()
    print(f"Images with a non-empty predicted mask: {int(usable.sum())} of {len(d)}; empty predictions: {int((~usable).sum())}")
    rho = float(spearmanr(d.loc[usable, "certainty"], d.loc[usable, "dice"]).statistic)
    auc = auc_ovr(d.loc[usable, "certainty"].to_numpy(), (d.loc[usable, "dice"] >= 0.7).to_numpy())
    print(f"Spearman correlation certainty vs Dice: {rho:.3f}; AUROC of certainty for 'Dice >= 0.7': {auc:.3f}")
    bins = pd.cut(d["certainty"], [0, 0.7, 0.8, 0.9, 0.95, 1.0], include_lowest=True)
    rows = [{"certainty": str(b), "images": int(len(g)), "mean Dice": g["dice"].mean(), "median Dice": g["dice"].median(),
             "share Dice<0.5": (g["dice"] < 0.5).mean()} for b, g in d.groupby(bins, observed=True)]
    rows.append({"certainty": "empty prediction", "images": int((~usable).sum()), "mean Dice": d.loc[~usable, "dice"].mean(),
                 "median Dice": d.loc[~usable, "dice"].median(), "share Dice<0.5": (d.loc[~usable, "dice"] < 0.5).mean()})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    tau, why, curve = choose_show_threshold(d)
    shown = (d["certainty"] >= tau) & (d["area"] >= MIN_AREA_SHOW)
    tau_high = float(d.loc[shown, "certainty"].median())
    print("\nShow-outline threshold by rule (shown = certainty >= threshold and area >= "
          f"{100 * MIN_AREA_SHOW:.2f}% of the image):")
    print(curve[curve["threshold"].isin([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99])].round(3).to_string(index=False))
    print(f"\nshow_threshold = {tau:.2f} ({why})\nhigh_threshold = {tau_high:.3f} (median certainty of the shown outlines)")
    bands = {"high": band_stats(d, shown & (d["certainty"] >= tau_high)),
             "moderate": band_stats(d, shown & (d["certainty"] < tau_high)),
             "withheld": band_stats(d, ~shown)}
    print("\nBands on validation (Dice against the expert outline):")
    print(pd.DataFrame(bands).T.round(3).to_string())

    # ---- B. segmenter on no-tumor scans
    print("\n=== B. What the segmenter does on no-tumor scans ===")
    tumor, none = frame[frame["tumor"]], frame[~frame["tumor"]]
    print(f"No-tumor images: {len(none)}; with any predicted pixel: {int((none['area'] > 0).sum())}; "
          f"median area when present {100 * none.loc[none['area'] > 0, 'area'].median():.2f}% of the image" if (none["area"] > 0).any()
          else f"No-tumor images: {len(none)}; none has any predicted pixel.")
    rows = [{"min area (% of image)": 100 * a, "tumor images with area >= min": (tumor["area"] >= a).mean(),
             "no-tumor images with area >= min": (none["area"] >= a).mean()} for a in AREA_GRID]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"Segmenter alone, tumor vs no-tumor, AUROC: by peak probability {auc_ovr(frame['peak'].to_numpy(), frame['tumor'].to_numpy()):.3f}, "
          f"by predicted area {auc_ovr(frame['area'].to_numpy(), frame['tumor'].to_numpy()):.3f}")

    # ---- C. agreement analysis
    print("\n=== C. Would classifier-vs-segmenter disagreement flag classifier errors? (analysis only) ===")
    answered = frame["cls_answered"]
    wrong = frame["cls_pred"] != frame["class"]
    rows = []
    for a in AREA_GRID:
        seg_tumor = frame["area"] >= a
        conflict = answered & (((frame["cls_pred"] == "no_tumor") & seg_tumor) | ((frame["cls_pred"] != "no_tumor") & ~seg_tumor))
        rows.append({"min area (% of image)": 100 * a, "answered images": int(answered.sum()), "conflicts": int(conflict.sum()),
                     "conflicts that are classifier errors": int((conflict & wrong).sum()),
                     "correct answers flagged": int((conflict & ~wrong).sum()), "share of correct answers flagged": float((conflict & ~wrong).sum() / max((answered & ~wrong).sum(), 1))})
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"Classifier errors among answered validation images: {int((answered & wrong).sum())} (too few to judge the rule reliably).")

    # ---- outputs
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT_DIR / "validation_per_image.csv", index=False)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for cls_name, g in d.groupby("class"):
        axes[0].scatter(g["certainty"], g["dice"], s=12, alpha=0.6, label=cls_name)
    axes[0].axvline(tau, color="grey", linestyle="--", label=f"show threshold {tau:.2f}")
    axes[0].set(xlabel="mask certainty (mean probability inside the mask)", ylabel="Dice vs expert outline", title=f"certainty vs Dice (Spearman {rho:.2f})")
    axes[0].legend(fontsize=8)
    names = ["high", "moderate", "withheld"]
    axes[1].bar(names, [bands[n]["mean_dice"] for n in names], color=["tab:green", "tab:orange", "tab:red"])
    for i, n in enumerate(names):
        axes[1].text(i, bands[n]["mean_dice"] + 0.01, f"n={bands[n]['images']}", ha="center", fontsize=9)
    axes[1].set(ylim=(0, 1.05), ylabel="mean Dice", title="outline quality by band")
    clip = lambda s: np.clip(s, 1e-5, None) * 100
    axes[2].hist(clip(tumor["area"]), bins=np.geomspace(1e-3, 30, 30), alpha=0.7, label=f"tumor ({len(tumor)})")
    axes[2].hist(clip(none["area"]), bins=np.geomspace(1e-3, 30, 30), alpha=0.7, label=f"no tumor ({len(none)})")
    axes[2].set(xscale="log", yscale="log", xlabel="predicted area (% of image; 0 shown at 0.001)", ylabel="images", title="segmenter output on tumor vs no-tumor scans")
    axes[2].legend(fontsize=8)
    axes[3].plot(curve["coverage"], curve["mean_dice_shown"], marker=".")
    axes[3].scatter([curve.loc[curve["threshold"] == tau, "coverage"].iloc[0]], [curve.loc[curve["threshold"] == tau, "mean_dice_shown"].iloc[0]], color="red", zorder=3, label="chosen")
    axes[3].set(xlabel="share of tumor images that get an outline", ylabel="mean Dice of the shown outlines", title="what withholding outlines buys")
    axes[3].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "reliability_study.png", dpi=110)
    plt.close(fig)

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "derived_from": "validation split only",
        "segmentation": {"model": "UNet++ (resnet18 encoder)", "image_size": tr.IMG_SIZE, "probability_threshold": thr,
                         "min_area_fraction": MIN_AREA_SHOW, "certainty_metric": "mean probability inside the predicted mask",
                         "show_threshold": tau, "high_threshold": tau_high, "rule": why, "target_mean_dice": TARGET_MEAN_DICE,
                         "min_coverage": MIN_COVERAGE, "validation_bands": bands, "spearman_certainty_vs_dice": rho,
                         "parity": {"mean_dice_this_pipeline": float(d["dice"].mean()), "reference": REFERENCE_VAL_DICE, "images": int(len(d))}},
        "no_tumor_behaviour": {"images": int(len(none)), "with_any_predicted_pixel": int((none["area"] > 0).sum())},
        "agreement_rule": {"adopted": False, "reason": "analysis only; too few classifier errors on validation to judge it"},
        "notes": ["Derived on the validation split; image-level split without patient IDs, so optimistic.",
                  "Certainty is an empirical indicator calibrated against Dice on validation, not a guarantee for a new image.",
                  "The segmenter was trained only on tumor scans; outlines are shown only after the classifier has answered 'tumor'."]},
        indent=2, default=float), encoding="utf-8")
    print(f"\nSaved {CONFIG_PATH}\nSaved {OUT_DIR / 'validation_per_image.csv'} and {OUT_DIR / 'reliability_study.png'}\nTime: {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()