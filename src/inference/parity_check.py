"""Does the APP pipeline reproduce the offline results? End-to-end check through src/inference/pipeline.py.

    python -m src.inference.parity_check                 # VALIDATION split (default; the test set stays untouched)
    python -m src.inference.parity_check --split test    # ONE-TIME final check on the test split (locked afterwards; --again to repeat)

Every image of the split goes in as a RAW FILE and comes out as an app decision. Checks:
  A. classifier probabilities equal the saved ones from training/evaluation (val_predictions.csv / test_predictions.csv)
  B. segmentation Dice (raw prediction vs expert outline) equals the reported value
  C. calibrated decisions (answered / inconclusive / wrong) match calibration.json (validation)
  D. app behaviour: decision states per class, quality of the shown outlines, outlines on no-tumor scans, false rejections by the input checks
No threshold is changed here; nothing is tuned on the split.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.classification.dataset import CLASSES, ROOT, load_manifest
from src.inference.pipeline import Pipeline
from src.inference.reliability_study import SEG_MANIFEST, dice_of, load_mask, resolve

CLS_MODEL = "efficientnet_b0"
OUT_DIR = ROOT / "outputs" / "inference"
REFERENCE_TEST_DICE = 0.868
PROB_TOLERANCE = 0.01
DICE_TOLERANCE = 0.01


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end parity check of the app pipeline")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--again", action="store_true", help="repeat the test-split check (it is recorded as a repeat)")
    args = parser.parse_args()
    split = args.split
    lock = OUT_DIR / "parity_test.json"
    if split == "test" and lock.exists() and not args.again:
        raise SystemExit(f"The test-split parity check was already run ({lock}). Use --again only if you really need a repeat.")
    started = time.perf_counter()

    manifest = load_manifest()
    rows = manifest[manifest["assigned_split"] == split].reset_index(drop=True)
    saved_path = ROOT / "outputs" / "classification" / CLS_MODEL / ("val_predictions.csv" if split == "validation" else "test_predictions.csv")
    saved = pd.read_csv(saved_path).set_index("filename")
    pipe = Pipeline(CLS_MODEL)
    thr = pipe.seg_threshold

    names = ["validation", "val"] if split == "validation" else ["test"]
    seg = pd.read_csv(SEG_MANIFEST, usecols=["filename", "mask_path", "mask_threshold", "assigned_split"])
    seg = seg[seg["assigned_split"].astype(str).str.lower().isin(names) & seg["filename"].isin(set(rows["filename"]))]
    gt = {f: load_mask(p, t) for f, p, t in zip(seg["filename"], seg["mask_path"], seg["mask_threshold"])}
    print(f"\nSplit: {split}. Images: {len(rows)}; with an expert outline: {len(gt)}. Segmentation threshold {thr:.2f}.")

    records, raw = [], []
    for _, r in tqdm(rows.iterrows(), total=len(rows), desc=f"app pipeline on {split} files", ncols=110):
        res = pipe.analyse(resolve(r["relative_path"]), force_segmentation=r["filename"] in gt)
        dice_raw = dice_of(res.probs240 >= thr, gt[r["filename"]]) if (r["filename"] in gt and res.probs240 is not None) else np.nan
        raw.append(res.raw_probs if res.raw_probs is not None else np.full(len(CLASSES), np.nan))
        records.append({"filename": r["filename"], "true": r["class"], "status": res.status, "label": res.label, "answered": res.answered,
                        "confidence": res.confidence, "errors": ";".join(e["code"] for e in res.errors),
                        "warnings": ";".join(w["code"] for w in res.warnings), "certainty": res.certainty, "band": res.band,
                        "outline_shown": res.outline_shown, "dice_raw": dice_raw,
                        "dice_shown": dice_raw if res.outline_shown else np.nan})
    df = pd.DataFrame(records)
    raw = np.vstack(raw)

    print("\n=== A. Classifier probabilities vs the saved ones ===")
    ref = saved.loc[df["filename"], [f"p_{c}" for c in CLASSES]].to_numpy(dtype=np.float64)
    diff = np.abs(raw - ref)
    mismatches = int((raw.argmax(axis=1) != ref.argmax(axis=1)).sum())
    print(f"Images compared: {len(df)}; max |difference| {np.nanmax(diff):.6f}; mean {np.nanmean(diff):.6f}; predicted-class mismatches: {mismatches}")
    accuracy = float((np.array(CLASSES)[raw.argmax(axis=1)] == df["true"]).mean())
    print(f"Accuracy of the raw predictions through the app pipeline: {accuracy:.4f}")
    classifier_ok = bool(np.nanmax(diff) <= PROB_TOLERANCE and mismatches == 0)

    print("\n=== B. Segmentation Dice from raw files ===")
    dice_mean = float(df["dice_raw"].mean())
    reference = REFERENCE_TEST_DICE if split == "test" else float(pipe.seg_cfg["parity"]["mean_dice_this_pipeline"])
    print(f"Images with an expert outline: {int(df['dice_raw'].notna().sum())}; mean Dice {dice_mean:.4f}; reference {reference:.4f}; difference {dice_mean - reference:+.4f}")
    segmentation_ok = bool(abs(dice_mean - reference) <= DICE_TOLERANCE)

    print("\n=== C. Calibrated decisions ===")
    valid = df[df["status"] != "not_suitable"]
    answered = valid[valid["answered"]]
    wrong = int((answered["label"] != answered["true"]).sum())
    print(f"Answered {len(answered)} of {len(valid)}; inconclusive {len(valid) - len(answered)}; wrong answers {wrong}; "
          f"answered accuracy {1 - wrong / max(len(answered), 1):.4f}")
    if split == "validation":
        rule = pipe.cal["validation_final_rule"]
        print(f"calibration.json (validation): answered {rule['answered']} of {rule['total']}, inconclusive {rule['inconclusive']}, wrong answers {rule['wrong_answers']}")
    decisions_ok = (split == "test") or (len(answered) == rule["answered"] and wrong == rule["wrong_answers"])

    print("\n=== D. App behaviour ===")
    print("Decision state by true class:")
    print(pd.crosstab(df["true"], df["status"]).to_string())
    shown = df[df["outline_shown"] & df["dice_shown"].notna()]
    if len(shown):
        print(f"\nOutlines shown with an expert outline available: {len(shown)}; mean Dice {shown['dice_shown'].mean():.3f}; "
              f"median {shown['dice_shown'].median():.3f}; share with Dice < 0.5: {(shown['dice_shown'] < 0.5).mean():.3f}")
        print(shown.groupby("band")["dice_shown"].agg(["count", "mean"]).round(3).to_string())
    on_clear = df[(df["true"] == "no_tumor") & df["outline_shown"]]
    print(f"Outlines drawn on true no-tumor scans (only possible if the classifier said 'tumor'): {len(on_clear)}")
    rejected = df[df["status"] == "not_suitable"]
    print(f"False rejections by the input checks (every image here is a genuine MRI slice): {len(rejected)}")
    warn = df["warnings"].str.split(";").explode().replace("", np.nan).dropna().value_counts()
    print("Input warnings raised:" + ("" if len(warn) else " none"))
    if len(warn):
        print(warn.to_string())
    behaviour_ok = len(rejected) == 0

    verdict = {"classifier_parity": classifier_ok, "segmentation_parity": segmentation_ok, "decisions_match_calibration": bool(decisions_ok),
               "no_false_rejections": behaviour_ok}
    print("\n=== Verdict ===")
    for name, ok in verdict.items():
        print(f"{'OK     ' if ok else 'PROBLEM'} {name}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"parity_{split}_per_image.csv", index=False)
    summary = {"split": split, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "images": int(len(df)), "verdict": verdict,
               "max_probability_difference": float(np.nanmax(diff)), "class_mismatches": mismatches, "mean_dice": dice_mean,
               "reference_dice": reference, "answered": int(len(answered)), "wrong_answers": wrong,
               "false_rejections": int(len(rejected)), "repeat": bool(args.again and split == "test")}
    (lock if split == "test" else OUT_DIR / "parity_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT_DIR}. Time: {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()