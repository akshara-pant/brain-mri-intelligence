"""Evaluate a trained classifier on the TEST split, once per model.

    python -m src.classification.evaluate efficientnet_b0          # the selected model, with its validation calibration
    python -m src.classification.evaluate mobilenet_v3_large       # comparison only: NOT used for selection
    python -m src.classification.evaluate resnet18                 # comparison only: NOT used for selection
    python -m src.classification.evaluate efficientnet_b0 --again  # recompute; recorded as a repeat, not a clean result

A lock file (outputs/classification/<model>/metrics_test.json) prevents accidental repeats. Temperature and thresholds come from
models/classification/<model>/calibration.json (fitted on VALIDATION) and are applied as they are, never retuned on test.
Outputs in outputs/classification/<model>/: metrics_test.json, test_predictions.csv, per_class_test.csv, confusion_test.png,
roc_test.png, reliability_test.png.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch

from src.classification.audit_size_shortcut import wilson
from src.classification.calibrate import NO_TUMOR, brier, decide, summary, temper
from src.classification.common import (RUNTIME, apply_runtime, build_model, compute_metrics, plot_confusion, plot_reliability,
                                       plot_roc, predict_probs)
from src.classification.dataset import CLASSES, IMG_SIZE, ROOT, load_data, load_manifest

SELECTED_MODEL = "efficientnet_b0"
INVENTORY = ROOT / "outputs" / "metrics" / "classification_inventory.csv"
N_BOOT = 1000
SEED = 42
GROUPS = ["512x512", "other size"]


def bootstrap(y: np.ndarray, p: np.ndarray) -> dict:
    rng, n = np.random.default_rng(SEED), len(y)
    acc, f1 = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        m = compute_metrics(y[idx], p[idx])
        acc.append(m["accuracy"])
        f1.append(m["macro_f1"])
    return {"accuracy": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
            "macro_f1": [float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))]}


def size_audit(frame: pd.DataFrame) -> dict:
    frame = frame.copy()
    frame["group"] = np.where((frame["width"] == 512) & (frame["height"] == 512), "512x512", "other size")
    frame["true_tumor"], frame["pred_tumor"] = frame["true"] != "no_tumor", frame["pred"] != "no_tumor"
    print("\nImages per class and size group (test):")
    print(pd.crosstab(frame["true"], frame["group"]).reindex(index=CLASSES, columns=GROUPS, fill_value=0).to_string())
    rows = []
    for cls in CLASSES:
        for group in GROUPS:
            sub = frame[(frame["true"] == cls) & (frame["group"] == group)]
            k, n = int((sub["pred"] == cls).sum()), len(sub)
            lo, hi = wilson(k, n)
            rows.append({"class": cls, "group": group, "images": n, "recall": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi})
    recall = pd.DataFrame(rows)
    shown = recall.assign(**{"95% CI": [f"{a:.2f}-{b:.2f}" if n else "n/a" for a, b, n in zip(recall.ci_low, recall.ci_high, recall.images)]})
    print("\nRecall per class and size group (Wilson 95% intervals; small groups are wide):")
    print(shown[["class", "group", "images", "recall", "95% CI"]].round(3).to_string(index=False))
    by_group = []
    for group in GROUPS:
        g = frame[frame["group"] == group]
        tumor, none = g[g["true_tumor"]], g[~g["true_tumor"]]
        by_group.append({"group": group, "tumor images": len(tumor), "tumors called tumor": float(tumor["pred_tumor"].mean()) if len(tumor) else float("nan"),
                         "no-tumor images": len(none), "no-tumor called no-tumor": float((~none["pred_tumor"]).mean()) if len(none) else float("nan"),
                         "accuracy": float((g["true"] == g["pred"]).mean())})
    by_group = pd.DataFrame(by_group)
    print("\nBy size group:")
    print(by_group.round(3).to_string(index=False))
    size_rule = frame["group"] == "512x512"
    comparison = {"model": float((frame["pred_tumor"] == frame["true_tumor"]).mean()), "size_only_rule": float((size_rule == frame["true_tumor"]).mean()),
                  "always_tumor": float(frame["true_tumor"].mean())}
    print(f"\nTumor-vs-no-tumor accuracy on test: model {comparison['model']:.3f}, size-only rule {comparison['size_only_rule']:.3f}, "
          f"always-'tumor' {comparison['always_tumor']:.3f}")
    return {"recall": recall.to_dict(orient="records"), "by_group": by_group.to_dict(orient="records"), "tumor_vs_no_tumor_accuracy": comparison}


def main() -> None:
    parser = argparse.ArgumentParser(description="one-time test evaluation of a trained classifier")
    parser.add_argument("model", help="efficientnet_b0 | mobilenet_v3_large | resnet18")
    parser.add_argument("--again", action="store_true", help="recompute (recorded as a repeat)")
    args = parser.parse_args()
    arch = args.model
    out_dir, model_dir = ROOT / "outputs" / "classification" / arch, ROOT / "models" / "classification" / arch
    best_path, lock, first = model_dir / "best.pt", out_dir / "metrics_test.json", out_dir / "metrics_test_first.json"
    if not best_path.exists():
        raise SystemExit(f"{best_path} not found. Train the model first.")
    if lock.exists() and not args.again:
        raise SystemExit(f"The test split was already evaluated for {arch} ({lock}). Use --again to recompute; "
                         "that result is recorded as a repeat, not a clean test result.")
    ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    if ckpt["arch"] != arch or ckpt["classes"] != CLASSES or ckpt["img_size"] != IMG_SIZE:
        raise SystemExit("best.pt does not match this model or the dataset settings.")
    cal_path = model_dir / "calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None
    if cal and (cal["model"] != arch or cal["classes"] != CLASSES):
        raise SystemExit("calibration.json does not match this model.")
    selected = arch == SELECTED_MODEL
    if selected and cal is None:
        raise SystemExit(f"The selected model needs {cal_path}. Run: python -m src.classification.calibrate {arch}")

    summary_path = out_dir / "summary.json"
    runtime = json.loads(summary_path.read_text(encoding="utf-8")).get("runtime", RUNTIME) if summary_path.exists() else RUNTIME
    model = build_model(arch, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    apply_runtime(model, runtime)
    role = "SELECTED model" if selected else "comparison only (NOT used for selection)"
    print(f"\n=== TEST evaluation: {arch} [{role}] ===\nBest epoch {ckpt['epoch']}, checkpoint chosen on validation macro-F1 {ckpt['val']['macro_f1']:.4f}.")

    data, _ = load_data(("test",))
    y, names = data["test"]["y"].numpy(), data["test"]["names"]
    probs = predict_probs(model, data["test"]["x"], desc="test").astype(np.float64)
    probs /= probs.sum(axis=1, keepdims=True)
    m = compute_metrics(y, probs)
    ci = bootstrap(y, probs)
    n = len(y)
    pc = m["per_class"]
    table = pd.DataFrame({"precision": pc["precision"], "recall": pc["recall"], "f1": pc["f1"], "roc_auc": pc["auc"], "support": pc["support"].astype(int)}, index=CLASSES)

    print(f"\nTest images: {n}")
    print(f"Accuracy {m['accuracy']:.4f} (95% CI {ci['accuracy'][0]:.4f}-{ci['accuracy'][1]:.4f}), macro precision {m['macro_precision']:.4f}, "
          f"macro recall {m['macro_recall']:.4f}, macro F1 {m['macro_f1']:.4f} (95% CI {ci['macro_f1'][0]:.4f}-{ci['macro_f1'][1]:.4f}), "
          f"macro ROC-AUC {m['macro_auc']:.4f}, loss {m['loss']:.4f}, ECE {m['ece']:.4f}")
    print("\nPer class (test):")
    print(table.round(4).to_string())
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(m["confusion"], index=CLASSES, columns=CLASSES).to_string())
    print("(Intervals resample images and ignore same-patient dependence, so they are too narrow.)")

    frame = pd.DataFrame({"filename": names, "true": [CLASSES[i] for i in y], "pred": [CLASSES[i] for i in probs.argmax(axis=1)]})
    for c, name in enumerate(CLASSES):
        frame[f"p_{name}"] = probs[:, c]
    frame["confidence"] = probs.max(axis=1)
    frame = (frame.merge(load_manifest()[["filename", "plane"]], on="filename", how="left")
                  .merge(pd.read_csv(INVENTORY, usecols=["filename", "width", "height"]), on="filename", how="left"))

    calibration_block, p_cal = None, None
    if cal:
        t, tau_g, tau_n = cal["temperature"], cal["threshold_general"], cal["threshold_notumor"]
        p_cal = temper(probs, t)
        before, after = summary(probs, y), summary(p_cal, y)
        pred_cal, inconclusive = decide(p_cal, tau_g, tau_n)
        answered, tumors = ~inconclusive, y != NO_TUMOR
        wrong_answers = answered & (pred_cal != y)
        clear = answered & tumors & (pred_cal == NO_TUMOR)
        frame["calibrated_confidence"], frame["inconclusive"] = p_cal.max(axis=1), inconclusive
        v = cal["validation_final_rule"]
        print(f"\nCalibration from validation: T = {t:.3f}, threshold_general = {tau_g:.2f}, threshold_notumor = {tau_n:.2f} (applied, not retuned)")
        print(pd.DataFrame({"before (test)": before, "after (test)": after}).T.round(4).to_string())
        print(f"\nAbstention rule on TEST (validation values in brackets):")
        print(f"  answered {int(answered.sum())} of {n} ({100 * answered.mean():.1f}%) [{100 * v['answered'] / v['total']:.1f}%], inconclusive {int(inconclusive.sum())} [{v['inconclusive']}]")
        print(f"  answered accuracy {((pred_cal == y)[answered]).mean():.4f} [{v['answered_accuracy']:.4f}], wrong answers {int(wrong_answers.sum())} [{v['wrong_answers']}]")
        print(f"  tumors called 'no tumor' and answered: {int(clear.sum())} of {int(tumors.sum())} [{v['tumors_called_clear']} of {v['tumors']}] "
              f"(95% upper bound {100 * wilson(int(clear.sum()), int(tumors.sum()))[1]:.2f}%)")
        print("  inconclusive by true class: " + ", ".join(f"{c} {int(inconclusive[y == i].sum())}/{int((y == i).sum())}" for i, c in enumerate(CLASSES)))
        calibration_block = {"temperature": t, "threshold_general": tau_g, "threshold_notumor": tau_n, "before": before, "after": after,
                             "answered": int(answered.sum()), "inconclusive": int(inconclusive.sum()), "wrong_answers": int(wrong_answers.sum()),
                             "answered_accuracy": float((pred_cal == y)[answered].mean()), "tumors_called_clear": int(clear.sum()), "tumors": int(tumors.sum())}

    wrong = frame["true"] != frame["pred"]
    cols = ["filename", "true", "pred", "confidence"] + (["calibrated_confidence", "inconclusive"] if cal else [])
    print(f"\nTest errors ({int(wrong.sum())}):")
    print(frame.loc[wrong, cols].round(3).to_string(index=False) if wrong.any() else "none")
    print("\nAccuracy by plane (from the filename):")
    plane = frame.groupby("plane").apply(lambda g: pd.Series({"images": len(g), "accuracy": float((g["true"] == g["pred"]).mean()), "errors": int((g["true"] != g["pred"]).sum())}), include_groups=False)
    print(plane.round(3).to_string())
    audit = size_audit(frame)

    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "test_predictions.csv", index=False)
    table.to_csv(out_dir / "per_class_test.csv")
    plot_confusion(m["confusion"], out_dir / "confusion_test.png", "test")
    plot_roc(y, probs, pc["auc"], out_dir / "roc_test.png", "test")
    plot_reliability(m["bins"], m["ece"], out_dir / "reliability_test.png", "test")
    if args.again and lock.exists() and not first.exists():
        shutil.copy2(lock, first)
    lock.write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": arch, "role": role, "repeat_evaluation": bool(args.again),
        "best_epoch": int(ckpt["epoch"]), "validation_macro_f1_at_selection": ckpt["val"]["macro_f1"], "test_images": int(n),
        "metrics": {k: float(m[k]) for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc", "loss", "ece")},
        "bootstrap_95ci": ci, "per_class": table.round(5).to_dict(orient="index"), "confusion": m["confusion"].tolist(),
        "calibrated_rule": calibration_block, "plane": plane.reset_index().to_dict(orient="records"), "size_audit": audit,
        "errors": frame.loc[wrong, cols].round(4).to_dict(orient="records"),
        "notes": ["Scored once on the test split; temperature and thresholds come from validation and were not retuned.",
                  "Image-level split without patient IDs: scores and bootstrap intervals are optimistic.",
                  "Image size is predictive of the class in this dataset (see size_audit); the audit only shows whether the model works on 512x512 images, it cannot prove the model reads tumor tissue.",
                  "Single 2D T1-contrast slices; no external validation; research prototype, not for clinical use."]},
        indent=2, default=float), encoding="utf-8")
    print(f"\nSaved to {out_dir}: metrics_test.json, test_predictions.csv, per_class_test.csv, confusion_test.png, roc_test.png, reliability_test.png")


if __name__ == "__main__":
    main()