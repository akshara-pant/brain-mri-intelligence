"""Shortcut audit: does a trained classifier work as well on 512x512 images as on the other sizes?

    python -m src.classification.audit_size_shortcut resnet18
    python -m src.classification.audit_size_shortcut mobilenet_v3_large
    python -m src.classification.audit_size_shortcut efficientnet_b0

Reads outputs/classification/<model>/val_predictions.csv (VALIDATION only; the test split is not touched) and the original
image sizes from outputs/metrics/classification_inventory.csv. In this dataset, 68.5% of no-tumor images are not 512x512,
against 0% of glioma, so image size alone separates tumor from no-tumor surprisingly well. A model that relies on that cue
will do much worse on the no-tumor images that ARE 512x512.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.classification.dataset import CLASSES, ROOT

INVENTORY = ROOT / "outputs" / "metrics" / "classification_inventory.csv"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p, denom = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(centre - half), float(centre + half)


def main() -> None:
    parser = argparse.ArgumentParser(description="size-shortcut audit on validation predictions")
    parser.add_argument("model", help="resnet18 | mobilenet_v3_large | efficientnet_b0")
    path = ROOT / "outputs" / "classification" / parser.parse_args().model / "val_predictions.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Train the model first.")
    sizes = pd.read_csv(INVENTORY, usecols=["filename", "width", "height"])
    d = pd.read_csv(path).merge(sizes, on="filename", how="left")
    if d["width"].isna().any():
        raise SystemExit("some validation images have no size in the inventory.")
    d["group"] = np.where((d["width"] == 512) & (d["height"] == 512), "512x512", "other size")
    d["true_tumor"], d["pred_tumor"] = d["true"] != "no_tumor", d["pred"] != "no_tumor"
    groups = ["512x512", "other size"]

    print(f"Validation images: {len(d)}\n\nImages per class and size group:")
    print(pd.crosstab(d["true"], d["group"]).reindex(index=CLASSES, columns=groups, fill_value=0).to_string())

    print("\nAccuracy by size group:")
    print(d.groupby("group").apply(lambda g: pd.Series({"images": len(g), "accuracy": (g["true"] == g["pred"]).mean()}),
                                   include_groups=False).round(3).to_string())

    rows = []
    for cls in CLASSES:
        for group in groups:
            sub = d[(d["true"] == cls) & (d["group"] == group)]
            k, n = int((sub["pred"] == cls).sum()), len(sub)
            lo, hi = wilson(k, n)
            rows.append({"class": cls, "group": group, "images": n, "recall": k / n if n else np.nan,
                         "95% CI": f"{lo:.2f}-{hi:.2f}" if n else "n/a"})
    print("\nRecall per class and size group (Wilson 95% intervals; small groups are wide):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\nTumor versus no-tumor, by size group:")
    rows = []
    for group in groups:
        g = d[d["group"] == group]
        tumor, none = g[g["true_tumor"]], g[~g["true_tumor"]]
        rows.append({"group": group, "tumor images": len(tumor), "tumors called tumor": (tumor["pred_tumor"].mean() if len(tumor) else np.nan),
                     "no-tumor images": len(none), "no-tumor called no-tumor": ((~none["pred_tumor"]).mean() if len(none) else np.nan)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    size_rule = d["group"] == "512x512"  # "other size -> no tumor, 512x512 -> tumor"
    print(f"\nTumor-vs-no-tumor accuracy on validation: model {(d['pred_tumor'] == d['true_tumor']).mean():.3f}, "
          f"size-only rule {(size_rule == d['true_tumor']).mean():.3f}, always-'tumor' {d['true_tumor'].mean():.3f}")
    print("Read: a large drop of no-tumor recall on 512x512 images, compared with the other sizes, means the model leans on the size cue.")


if __name__ == "__main__":
    main()