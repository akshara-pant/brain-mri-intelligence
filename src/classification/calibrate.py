"""Calibrate a trained classifier on the VALIDATION split: temperature scaling + "inconclusive" thresholds.

    python -m src.classification.calibrate efficientnet_b0

Reads outputs/classification/<model>/val_predictions.csv (saved by the trainer). Temperature scaling needs logits, but
softmax(log(p) / T) equals softmax(logits / T) because the shared offset cancels, so saved probabilities are enough.
The TEST split is not touched.

Decision rule (fixed in advance):
  conf = max calibrated probability
  - conf < threshold_general                      -> "inconclusive"
  - predicted no_tumor and conf < threshold_notumor -> "inconclusive"  (calling a tumor clear is the dangerous error)
  threshold_general: smallest threshold with answered accuracy >= TARGET_ACCURACY and coverage >= MIN_COVERAGE.
  threshold_notumor: max(threshold_general, NOTUMOR_FLOOR). The floor is a POLICY choice, not a value tuned on data:
  validation contains no tumor called "no tumor", so it cannot suggest a stricter number.
Outputs: models/classification/<model>/calibration.json (previous file kept as calibration_previous.json),
         outputs/classification/<model>/{calibration.png, calibration_curve.csv}.
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.classification.common import compute_metrics, reliability_bins
from src.classification.dataset import CLASSES, ROOT

SEED = 42
N_FOLDS = 5
TARGET_ACCURACY = 0.995
MIN_COVERAGE = 0.95
NOTUMOR_FLOOR = 0.90
GRID = np.round(np.arange(0.50, 0.9901, 0.01), 2)
NO_TUMOR = CLASSES.index("no_tumor")


def temper(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1.0)) / t
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(axis=1).mean())


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    coarse = np.geomspace(0.1, 10.0, 300)
    best = coarse[int(np.argmin([nll(temper(p, t), y) for t in coarse]))]
    fine = np.linspace(best * 0.95, best * 1.05, 201)
    return float(fine[int(np.argmin([nll(temper(p, t), y) for t in fine]))])


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    m = compute_metrics(y, p)
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "nll": m["loss"], "ece": m["ece"], "brier": brier(p, y)}


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return float("nan")
    p, denom = k / n, 1 + z * z / n
    return float(((p + z * z / (2 * n)) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom)


def cross_validated(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list]:
    folds = np.array_split(np.random.default_rng(SEED).permutation(len(y)), N_FOLDS)
    out, temps = np.zeros_like(p), []
    for k, held_out in enumerate(folds):
        fit_idx = np.concatenate([f for j, f in enumerate(folds) if j != k])
        t = fit_temperature(p[fit_idx], y[fit_idx])
        temps.append(t)
        out[held_out] = temper(p[held_out], t)
    return out, temps


def selective_curve(p: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    conf, pred, rows = p.max(axis=1), p.argmax(axis=1), []
    for tau in GRID:
        answered = conf >= tau
        n = int(answered.sum())
        correct = int((pred[answered] == y[answered]).sum())
        rows.append({"threshold": float(tau), "answered": n, "coverage": n / len(y),
                     "answered_accuracy": correct / n if n else float("nan"), "errors": n - correct,
                     "tumors_called_clear": int(((y != NO_TUMOR) & (pred == NO_TUMOR) & answered).sum())})
    return pd.DataFrame(rows)


def choose_general(curve: pd.DataFrame) -> tuple[float, str]:
    eligible = curve[curve["coverage"] >= MIN_COVERAGE]
    if eligible.empty:
        return float(curve["threshold"].iloc[0]), "no threshold keeps the minimum coverage; lowest threshold used"
    hit = eligible[eligible["answered_accuracy"] >= TARGET_ACCURACY]
    if not hit.empty:
        return float(hit["threshold"].iloc[0]), "smallest threshold with answered accuracy >= target and coverage >= minimum"
    best = eligible["answered_accuracy"].max()
    return (float(eligible[eligible["answered_accuracy"] == best]["threshold"].iloc[0]),
            "no threshold reaches the accuracy target; highest answered accuracy with coverage >= minimum (smallest such threshold)")


def decide(p: np.ndarray, tau_general: float, tau_notumor: float) -> tuple[np.ndarray, np.ndarray]:
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    return pred, (conf < tau_general) | ((pred == NO_TUMOR) & (conf < tau_notumor))


def main() -> None:
    parser = argparse.ArgumentParser(description="temperature scaling + inconclusive thresholds on the validation split")
    parser.add_argument("model", help="efficientnet_b0 | mobilenet_v3_large | resnet18")
    arch = parser.parse_args().model
    out_dir, model_dir = ROOT / "outputs" / "classification" / arch, ROOT / "models" / "classification" / arch
    source = out_dir / "val_predictions.csv"
    if not source.exists():
        raise SystemExit(f"{source} not found. Train the model first.")
    frame = pd.read_csv(source)
    p_raw = frame[[f"p_{c}" for c in CLASSES]].to_numpy(dtype=np.float64)
    p_raw /= p_raw.sum(axis=1, keepdims=True)
    y = np.array([CLASSES.index(t) for t in frame["true"]])
    n = len(y)
    print(f"\nModel: {arch}. Validation images: {n}. The test split is not used here.")

    t = fit_temperature(p_raw, y)
    p_cal = temper(p_raw, t)
    before, after = summary(p_raw, y), summary(p_cal, y)
    p_oof, temps = cross_validated(p_raw, y)
    oof = summary(p_oof, y)
    print(f"\nTemperature T = {t:.3f}  (T < 1 sharpens an under-confident model, T > 1 softens an over-confident one)")
    print(f"{N_FOLDS}-fold temperatures: " + ", ".join(f"{v:.3f}" for v in temps))
    table = pd.DataFrame({"before": before, "after (in-sample)": after, f"after ({N_FOLDS}-fold out-of-fold)": oof}).T
    print(table.round(4).to_string())
    print("Accuracy and macro-F1 do not change under temperature scaling (it keeps the argmax); NLL, ECE and Brier should improve.")

    curve = selective_curve(p_cal, y)
    tau_general, why = choose_general(curve)
    tau_notumor = max(tau_general, NOTUMOR_FLOOR)
    print(f"\nCoverage / answered accuracy by threshold (calibrated probabilities):")
    print(curve[curve["threshold"].isin([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99])].round(4).to_string(index=False))
    print(f"\nthreshold_general = {tau_general:.2f}  ({why})")
    print(f"threshold_notumor = {tau_notumor:.2f}  (max of the general threshold and the policy floor {NOTUMOR_FLOOR:.2f})")

    pred, inconclusive = decide(p_cal, tau_general, tau_notumor)
    answered = ~inconclusive
    n_ans = int(answered.sum())
    errors = answered & (pred != y)
    tumors = y != NO_TUMOR
    clear = answered & tumors & (pred == NO_TUMOR)
    print(f"\nFinal rule on validation (in-sample, so optimistic):")
    print(f"  answered {n_ans} of {n} ({100 * n_ans / n:.1f}%), inconclusive {int(inconclusive.sum())}")
    print(f"  answered accuracy {((pred == y)[answered]).mean():.4f}, wrong answers {int(errors.sum())}")
    print(f"  tumors called 'no tumor' and answered: {int(clear.sum())} of {int(tumors.sum())} "
          f"(95% upper bound on the true rate about {100 * wilson_upper(int(clear.sum()), int(tumors.sum())):.2f}%)")
    print("  inconclusive by true class: " + ", ".join(f"{c} {int(inconclusive[y == i].sum())}/{int((y == i).sum())}" for i, c in enumerate(CLASSES)))
    wrong = pred != y
    if wrong.any():
        listing = pd.DataFrame({"filename": frame["filename"][wrong], "true": frame["true"][wrong],
                                "pred": [CLASSES[i] for i in pred[wrong]], "calibrated_confidence": p_cal.max(axis=1)[wrong].round(3),
                                "flagged_inconclusive": inconclusive[wrong]})
        print(f"\nValidation errors ({int(wrong.sum())}) and whether the rule flags them:")
        print(listing.to_string(index=False))

    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out_dir / "calibration_curve.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for probs, label in ((p_raw, "before"), (p_cal, "after temperature scaling")):
        _, bins = reliability_bins(probs.max(axis=1), probs.argmax(axis=1) == y)
        conf_b, acc_b, count_b = (np.array(v) for v in zip(*bins))
        axes[0].scatter(conf_b, acc_b, s=20 + 300 * count_b / n, alpha=0.65, label=label)
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(xlabel="mean confidence", ylabel="accuracy", title=f"reliability (ECE {before['ece']:.3f} -> {after['ece']:.3f})")
    axes[0].legend(fontsize=8)
    axes[1].plot(curve["threshold"], curve["coverage"], label="coverage (share answered)")
    axes[1].plot(curve["threshold"], curve["answered_accuracy"], label="accuracy among answered")
    axes[1].axvline(tau_general, color="tab:green", linestyle="--", label=f"general {tau_general:.2f}")
    axes[1].axvline(tau_notumor, color="tab:red", linestyle=":", label=f"no-tumor {tau_notumor:.2f}")
    axes[1].set(xlabel="confidence threshold", title="what abstaining costs and buys")
    axes[1].legend(fontsize=8)
    conf = p_cal.max(axis=1)
    right = pred == y
    axes[2].hist(conf[right], bins=20, range=(0, 1), alpha=0.7, label=f"correct ({int(right.sum())})")
    axes[2].hist(conf[~right], bins=20, range=(0, 1), alpha=0.9, label=f"wrong ({int((~right).sum())})")
    axes[2].set(xlabel="calibrated confidence", ylabel="images (log scale)", title="confidence of right and wrong predictions", yscale="log")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "calibration.png", dpi=110)
    plt.close(fig)

    path = model_dir / "calibration.json"
    if path.exists():
        path.replace(model_dir / "calibration_previous.json")
    path.write_text(json.dumps({
        "model": arch, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "fitted_on": "validation split only", "classes": CLASSES,
        "temperature": t, "temperature_cv": temps, "threshold_general": tau_general, "threshold_notumor": tau_notumor,
        "rule": {"general": why, "target_accuracy": TARGET_ACCURACY, "min_coverage": MIN_COVERAGE,
                 "notumor": f"max(threshold_general, policy floor {NOTUMOR_FLOOR})"},
        "validation_before": before, "validation_after_in_sample": after, "validation_after_out_of_fold": oof,
        "validation_final_rule": {"answered": n_ans, "total": n, "inconclusive": int(inconclusive.sum()),
                                  "answered_accuracy": float((pred == y)[answered].mean()), "wrong_answers": int(errors.sum()),
                                  "tumors_called_clear": int(clear.sum()), "tumors": int(tumors.sum())},
        "notes": ["Fitted and scored on the same 595 validation images, so in-sample numbers are optimistic; see the out-of-fold row.",
                  "The no-tumor floor is a policy choice: validation has no tumor called 'no tumor', so it cannot tune a stricter value.",
                  "Image-level split without patient IDs; research prototype, not for clinical use."]}, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved {path}\nSaved {out_dir / 'calibration.png'} and {out_dir / 'calibration_curve.csv'}")


if __name__ == "__main__":
    main()