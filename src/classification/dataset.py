"""Classification data pipeline for BRISC 2025 (4 classes).

manifest (outputs/manifests/classification_manifest.csv)
  -> cached 224 x 224 uint8 arrays (data/processed/classification_cache_224.npz, rebuilt if the manifest changes)
  -> in-memory batches + light GPU-free augmentation.

The cache holds all splits, but load_data() only materialises the splits you ask for. The training scripts ask for
("train", "validation") so the test split is never loaded during training.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "outputs" / "manifests" / "classification_manifest.csv"
CACHE = ROOT / "data" / "processed" / "classification_cache_224.npz"
CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]
SPLITS = ("train", "validation", "test")
IMG_SIZE = 224


def load_manifest() -> pd.DataFrame:
    if not MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} not found. Run: python -m src.data.classification_manifest")
    manifest = pd.read_csv(MANIFEST)
    manifest = manifest[manifest["is_kept"].astype(str).str.lower() == "true"].reset_index(drop=True)
    expected = manifest["class"].map({c: i for i, c in enumerate(CLASSES)})
    if expected.isna().any() or not (expected == manifest["label"]).all():
        raise SystemExit("Class labels in the manifest do not match CLASSES.")
    unknown = sorted(set(manifest["assigned_split"]) - set(SPLITS))
    if unknown:
        raise SystemExit(f"Unexpected split names in the manifest: {unknown}")
    return manifest


def signature(manifest: pd.DataFrame) -> str:
    rows = sorted(f"{f}|{s}|{l}" for f, s, l in zip(manifest["filename"], manifest["assigned_split"], manifest["label"]))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def build_cache(manifest: pd.DataFrame, sig: str) -> None:
    print(f"Building the image cache ({len(manifest)} images at {IMG_SIZE} x {IMG_SIZE}); this happens once.")
    arrays, all_gray, odd_size = [], True, 0
    for path in tqdm(manifest["relative_path"], desc="caching images", ncols=110):
        image = Image.open(ROOT / path).convert("RGB")
        odd_size += int(image.size != (512, 512))
        array = np.asarray(image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
        if all_gray and not (np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(array[..., 1], array[..., 2])):
            all_gray = False
        arrays.append(array)
    if odd_size:
        print(f"WARNING: {odd_size} source images are not 512 x 512 and were resized to a square.")
    stack = np.stack(arrays)
    images = stack[..., 0][:, None] if all_gray else stack.transpose(0, 3, 1, 2)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, images=np.ascontiguousarray(images), labels=manifest["label"].to_numpy(),
             filenames=manifest["filename"].to_numpy().astype(str), splits=manifest["assigned_split"].to_numpy().astype(str),
             signature=np.array(sig), gray=np.array(all_gray))


def load_data(splits: tuple[str, ...]) -> tuple[dict, bool]:
    """Returns ({split: {"x": uint8 (N,C,H,W), "y": int64 (N,), "names": array}}, stored_as_grayscale)."""
    manifest = load_manifest()
    sig = signature(manifest)
    cached = None
    if CACHE.exists():
        candidate = np.load(CACHE, allow_pickle=False)
        if str(candidate["signature"]) == sig:
            cached = candidate
        else:
            print("The image cache does not match the current manifest; rebuilding.")
    if cached is None:
        build_cache(manifest, sig)
        cached = np.load(CACHE, allow_pickle=False)
    images, labels, names, split_names = cached["images"], cached["labels"], cached["filenames"], cached["splits"]
    out = {}
    for split in splits:
        idx = np.flatnonzero(split_names == split)
        out[split] = {"x": torch.from_numpy(images[idx]), "y": torch.from_numpy(labels[idx].astype(np.int64)), "names": names[idx]}
    return out, bool(cached["gray"])


def describe(data: dict, gray: bool) -> None:
    print(f"Images: {IMG_SIZE} x {IMG_SIZE}, stored as " + ("1-channel grayscale (the three RGB channels were identical)." if gray else "3-channel RGB."))
    rows = {}
    for split, d in data.items():
        counts = np.bincount(d["y"].numpy(), minlength=len(CLASSES)).tolist()
        rows[split] = {**dict(zip(CLASSES, counts)), "total": int(sum(counts))}
    print(pd.DataFrame(rows).T.to_string())
    sample = data["train"]["x"][::10].float() / 255
    print(f"Train pixel mean {sample.mean():.3f}, std {sample.std():.3f} (range 0-1)")


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Batched geometric + intensity augmentation on float images in [0, 1]. Black padding, like the scan background."""
    b = x.shape[0]
    u = lambda *shape: torch.rand(*shape, generator=gen) * 2 - 1  # uniform in [-1, 1]
    angle = u(b) * math.radians(10)
    scale = 1 + u(b) * 0.10
    shift = u(b, 2) * 0.05
    flip = torch.where(torch.rand(b, generator=gen) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos * flip, -sin, shift[:, 0]
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin * flip, cos, shift[:, 1]
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    contrast = (1 + u(b) * 0.10).view(b, 1, 1, 1)
    brightness = (u(b) * 0.05).view(b, 1, 1, 1)
    return ((x - mean) * contrast + mean + brightness).clamp_(0, 1)


def batches(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool, gen: torch.Generator | None = None,
            drop_last: bool = False):
    order = torch.randperm(len(y), generator=gen) if shuffle else torch.arange(len(y))
    for start in range(0, len(y), batch_size):
        idx = order[start:start + batch_size]
        if drop_last and len(idx) < batch_size:
            break
        yield x[idx].float().div_(255), y[idx]