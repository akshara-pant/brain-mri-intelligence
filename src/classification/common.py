"""Shared training core for the BRISC classification models.

Each model file (train_resnet18.py, train_mobilenet_v3.py, train_efficientnet_b0.py) passes its own hyperparameters here.
    python -m src.classification.train_resnet18 --check    # data, model, augmentation preview, speed profile + ETA; no training
    python -m src.classification.train_resnet18            # train (refuses to overwrite earlier results)
    python -m src.classification.train_resnet18 --resume   # continue an interrupted run
    python -m src.classification.train_resnet18 --fresh    # start again and overwrite

Protocol: FROZEN_EPOCHS epochs training only the head, then fine-tuning the whole network with warmup + cosine decay.
Best checkpoint = highest VALIDATION macro-F1. The TEST split is never loaded here.
Outputs: models/classification/<model>/{best,latest}.pt and outputs/classification/<model>/ (history.csv, summary.json,
curves.png, confusion_val.png, roc_val.png, reliability_val.png, per_class_val.csv, val_predictions.csv).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from scipy.stats import rankdata
from tqdm import tqdm

from src.classification.dataset import (CLASSES, IMG_SIZE, ROOT, augment, batches, describe, load_data,
                                        load_manifest, signature)

SEED = 42
FROZEN_EPOCHS = 1
LABEL_SMOOTHING = 0.1
WARMUP_STEPS = 100
MIN_LR_RATIO = 0.01
EVAL_BATCH = 64
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RUNTIME = {"threads": 4, "channels_last": False}
NOTES = [
    "Image-level split from the segmentation manifest plus a stratified random split; BRISC has no patient IDs, so slices of "
    "one patient can sit in different splits and scores are optimistic.",
    "The best checkpoint was chosen on the validation split, so validation scores are slightly optimistic. The test split was not used.",
    "Train metrics are computed on augmented images in training mode and are not comparable to validation one-to-one.",
    "Label smoothing (0.1) lowers confidence; calibration (temperature scaling) is a separate later step.",
    "ROC-AUC is one-vs-rest and macro-averaged. Macro recall equals balanced accuracy.",
    "Research prototype on 2D T1-contrast slices; no external validation; not for clinical use.",
]


# ----------------------------------------------------------------------------- model
class Classifier(nn.Module):
    """backbone + head. Input: float images in [0, 1], 1 or 3 channels. ImageNet normalisation is built in."""

    def __init__(self, arch: str, backbone: nn.Module, head: nn.Module, cam_layer: nn.Module):
        super().__init__()
        self.arch, self.backbone, self.head = arch, backbone, head
        self._cam_ref = [cam_layer]  # a plain list, so the layer is not registered twice in state_dict
        self.channels_last = False
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    @property
    def cam_layer(self) -> nn.Module:  # last convolutional block, used later by Grad-CAM
        return self._cam_ref[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return self.head(self.backbone(x))


def build_model(arch: str, pretrained: bool = True) -> Classifier:
    k = len(CLASSES)
    if arch == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        backbone = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4, m.avgpool, nn.Flatten(1))
        head, cam = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, k)), m.layer4[-1]
    elif arch == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None)
        backbone = nn.Sequential(m.features, m.avgpool, nn.Flatten(1), m.classifier[0], m.classifier[1])
        head, cam = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, k)), m.features[-1]
    elif arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        backbone = nn.Sequential(m.features, m.avgpool, nn.Flatten(1))
        head, cam = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, k)), m.features[-1]
    else:
        raise ValueError(f"unknown architecture {arch}")
    return Classifier(arch, backbone, head, cam)


def count_parameters(model: nn.Module) -> dict:
    count = lambda module: sum(p.numel() for p in module.parameters())
    return {"total": count(model), "backbone": count(model.backbone), "head": count(model.head)}


def set_phase(model: Classifier, phase: str) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = phase == "finetune"
    for p in model.head.parameters():
        p.requires_grad = True


def train_mode(model: Classifier, phase: str) -> None:
    model.train()
    if phase == "frozen":
        model.backbone.eval()  # keep BatchNorm statistics and stochastic depth fixed while the backbone is frozen


def apply_runtime(model: Classifier, runtime: dict) -> None:
    torch.set_num_threads(runtime["threads"])
    model.channels_last = runtime["channels_last"]
    model.to(memory_format=torch.channels_last if runtime["channels_last"] else torch.contiguous_format)


def make_optimizer(model: Classifier, config: dict) -> torch.optim.Optimizer:
    groups = [{"params": list(model.backbone.parameters()), "lr": config["lr_backbone"], "base_lr": config["lr_backbone"]},
              {"params": list(model.head.parameters()), "lr": config["lr_head"], "base_lr": config["lr_head"]}]
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def finetune_factor(step: int, total: int) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    t = min(1.0, (step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS))
    return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * t))


# ----------------------------------------------------------------------------- metrics
def auc_ovr(score: np.ndarray, positive: np.ndarray) -> float:
    n_pos = int(positive.sum())
    n_neg = len(positive) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def reliability_bins(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> tuple[float, list]:
    edges = np.linspace(0, 1, n_bins + 1)
    ids = np.minimum(np.digitize(conf, edges[1:-1]), n_bins - 1)
    ece, rows = 0.0, []
    for b in range(n_bins):
        mask = ids == b
        if mask.any():
            acc, c = float(correct[mask].mean()), float(conf[mask].mean())
            ece += float(mask.mean()) * abs(acc - c)
            rows.append((c, acc, int(mask.sum())))
    return float(ece), rows


def compute_metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    k = prob.shape[1]
    pred = prob.argmax(1)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp, support, predicted = np.diag(cm).astype(float), cm.sum(1).astype(float), cm.sum(0).astype(float)
    precision, recall = tp / np.maximum(predicted, 1), tp / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    auc = np.array([auc_ovr(prob[:, c], y == c) for c in range(k)])
    nll = float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    correct = pred == y
    ece, bins = reliability_bins(prob.max(1), correct)
    return {"loss": nll, "accuracy": float(correct.mean()), "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()), "macro_auc": float(np.nanmean(auc)),
            "ece": ece, "bins": bins, "confusion": cm,
            "per_class": {"precision": precision, "recall": recall, "f1": f1, "auc": auc, "support": support}}


# ----------------------------------------------------------------------------- training / evaluation
def train_epoch(model, data, optimizer, config, epoch, gen, phase) -> dict:
    x, y = data["train"]["x"], data["train"]["y"]
    bs = config["batch_size"]
    spe = len(y) // bs
    train_mode(model, phase)
    probs, labels, correct, seen = [], [], 0, 0
    bar = tqdm(total=spe, desc=f"epoch {epoch + 1:02d}/{config['epochs']} train [{phase}]", unit="batch", ncols=125, leave=False)
    start = time.perf_counter()
    for i, (xb, yb) in enumerate(batches(x, y, bs, True, gen, drop_last=True)):
        step = (epoch - FROZEN_EPOCHS) * spe + i
        factor = 1.0 if phase == "frozen" else finetune_factor(step, (config["epochs"] - FROZEN_EPOCHS) * spe)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        logits = model(augment(xb, gen))
        loss = F.cross_entropy(logits, yb, label_smoothing=LABEL_SMOOTHING)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        p = F.softmax(logits.detach().float(), dim=1)
        probs.append(p.numpy())
        labels.append(yb.numpy())
        correct += int((p.argmax(1) == yb).sum())
        seen += len(yb)
        bar.update(1)
        bar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{correct / seen:.3f}", img_s=f"{seen / (time.perf_counter() - start):.0f}")
    bar.close()
    metrics = compute_metrics(np.concatenate(labels), np.concatenate(probs))
    metrics["lr_backbone"], metrics["lr_head"] = optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"]
    return metrics


@torch.no_grad()
def predict_probs(model: Classifier, x: torch.Tensor, desc: str | None = None) -> np.ndarray:
    model.eval()
    out = []
    bar = tqdm(total=math.ceil(len(x) / EVAL_BATCH), desc=desc, unit="batch", ncols=125, leave=False) if desc else None
    for start in range(0, len(x), EVAL_BATCH):
        out.append(F.softmax(model(x[start:start + EVAL_BATCH].float().div_(255)).float(), dim=1).numpy())
        if bar:
            bar.update(1)
    if bar:
        bar.close()
    return np.concatenate(out)


def evaluate(model: Classifier, split_data: dict, desc: str | None = None) -> dict:
    probs = predict_probs(model, split_data["x"], desc)
    metrics = compute_metrics(split_data["y"].numpy(), probs)
    metrics["probs"] = probs
    return metrics


# ----------------------------------------------------------------------------- speed profile
def time_train_step(model, x, y, runtime, phase, steps=3) -> float:
    m = copy.deepcopy(model)
    apply_runtime(m, runtime)
    set_phase(m, phase)
    train_mode(m, phase)
    opt = make_optimizer(m, {"lr_backbone": 1e-4, "lr_head": 1e-4, "weight_decay": 0.0})
    gen, times = torch.Generator().manual_seed(0), []
    for i in range(steps + 1):
        start = time.perf_counter()
        loss = F.cross_entropy(m(augment(x, gen)), y, label_smoothing=LABEL_SMOOTHING)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i:
            times.append(time.perf_counter() - start)
    return float(np.mean(times))


@torch.no_grad()
def time_eval_step(model, x, runtime, steps=2) -> float:
    m = copy.deepcopy(model)
    apply_runtime(m, runtime)
    m.eval()
    times = []
    for i in range(steps + 1):
        start = time.perf_counter()
        m(x)
        if i:
            times.append(time.perf_counter() - start)
    return float(np.mean(times))


def profile_runtime(model, data, config) -> tuple[dict, dict]:
    bs = config["batch_size"]
    x, y = data["train"]["x"][:bs].float().div_(255), data["train"]["y"][:bs]
    xe = data["validation"]["x"][:EVAL_BATCH].float().div_(255)
    print(f"\nSpeed profile (batch {bs}, fine-tune step; a few seconds per candidate):")
    candidates = []
    for threads in sorted({4, min(8, os.cpu_count() or 4)}):
        for channels_last in (False, True):
            runtime = {"threads": threads, "channels_last": channels_last}
            seconds = time_train_step(model, x, y, runtime, "finetune")
            candidates.append((seconds, runtime))
            print(f"  threads={threads} channels_last={channels_last}: {seconds:.2f} s/step ({bs / seconds:.0f} img/s)")
    step_ft, runtime = min(candidates, key=lambda c: c[0])
    step_frozen = time_train_step(model, x, y, runtime, "frozen")
    eval_batch = time_eval_step(model, xe, runtime)
    spe = len(data["train"]["y"]) // bs
    val_seconds = math.ceil(len(data["validation"]["y"]) / EVAL_BATCH) * eval_batch
    frozen_epoch, ft_epoch = spe * step_frozen + val_seconds, spe * step_ft + val_seconds
    total = FROZEN_EPOCHS * frozen_epoch + (config["epochs"] - FROZEN_EPOCHS) * ft_epoch
    profile = {"chosen": runtime, "fine_tune_step_s": step_ft, "frozen_step_s": step_frozen, "eval_batch_s": eval_batch,
               "est_frozen_epoch_min": frozen_epoch / 60, "est_finetune_epoch_min": ft_epoch / 60, "est_total_min": total / 60}
    print(f"Chosen: {runtime}\nEstimate: frozen epoch {frozen_epoch / 60:.1f} min, fine-tune epoch {ft_epoch / 60:.1f} min, "
          f"{config['epochs']} epochs about {total / 60:.0f} min (a measured estimate, not a promise).")
    return runtime, profile


# ----------------------------------------------------------------------------- plots and reports
def plot_curves(history: pd.DataFrame, best_epoch: int, path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    e = history["epoch"]
    panels = [("loss", [("train_loss", "train"), ("val_loss", "validation")]),
              ("accuracy", [("train_acc", "train"), ("val_acc", "validation")]),
              ("macro F1", [("train_macro_f1", "train"), ("val_macro_f1", "validation")]),
              ("validation precision / recall / F1", [("val_macro_precision", "precision"), ("val_macro_recall", "recall"), ("val_macro_f1", "F1")]),
              ("macro ROC-AUC (one-vs-rest)", [("train_macro_auc", "train"), ("val_macro_auc", "validation")]),
              ("learning rate", [("lr_backbone", "backbone"), ("lr_head", "head")])]
    for ax, (title, series) in zip(axes.ravel(), panels):
        for column, label in series:
            ax.plot(e, history[column], marker="o", ms=3, label=label)
        ax.axvspan(0.5, FROZEN_EPOCHS + 0.5, color="grey", alpha=0.15)
        ax.axvline(best_epoch, color="tab:red", linestyle="--", alpha=0.7)
        ax.set_title(title)
        ax.set_xlabel("epoch (grey: frozen backbone, red: best checkpoint)")
        ax.grid(alpha=0.3)
        ax.legend()
        if title == "learning rate":
            ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    for ax, matrix, kind in ((axes[0], cm, "counts"), (axes[1], norm, "row-normalised (recall)")):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max())
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{title}: {kind}")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                text = f"{matrix[i, j]:d}" if kind == "counts" else f"{matrix[i, j]:.2f}"
                ax.text(j, i, text, ha="center", va="center", color="white" if matrix[i, j] > 0.6 * matrix.max() else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_roc(y: np.ndarray, prob: np.ndarray, auc: np.ndarray, path, split: str = "validation") -> None:
    fig, ax = plt.subplots(figsize=(6, 5.2))
    for c, name in enumerate(CLASSES):
        order = np.argsort(-prob[:, c], kind="mergesort")
        positive = (y == c)[order]
        tpr = np.r_[0, np.cumsum(positive) / max(positive.sum(), 1)]
        fpr = np.r_[0, np.cumsum(~positive) / max((~positive).sum(), 1)]
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc[c]:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(f"one-vs-rest ROC ({split}), macro AUC {np.nanmean(auc):.3f}")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_reliability(bins: list, ece: float, path, split: str = "validation") -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    conf, acc, count = (np.array(v) for v in zip(*bins))
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="perfect calibration")
    ax.scatter(conf, acc, s=20 + 400 * count / count.sum(), alpha=0.7, label="confidence bins (size = share of images)")
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"reliability, {split} (ECE {ece:.3f})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def augmentation_preview(data: dict, path) -> None:
    n = len(data["train"]["y"])
    idx = torch.linspace(0, n - 1, 8).long()
    x, y = data["train"]["x"][idx].float().div_(255), data["train"]["y"][idx]
    aug = augment(x, torch.Generator().manual_seed(0))
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
    for i in range(8):
        for row, image in enumerate((x[i], aug[i])):
            axes[row][i].imshow(image[0].numpy() if image.shape[0] == 1 else image.permute(1, 2, 0).numpy(), cmap="gray", vmin=0, vmax=1)
            axes[row][i].axis("off")
        axes[0][i].set_title(CLASSES[int(y[i])], fontsize=8)
    fig.suptitle("top: original 224 px images, bottom: the same images after augmentation")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- bookkeeping
def save_atomic(obj: dict, path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f} min"


def main(config: dict) -> None:
    parser = argparse.ArgumentParser(description=config["title"])
    parser.add_argument("--check", action="store_true", help="check data, model, augmentation and speed; no training")
    parser.add_argument("--resume", action="store_true", help="continue from latest.pt")
    parser.add_argument("--fresh", action="store_true", help="start again and overwrite earlier results")
    parser.add_argument("--epochs", type=int, help="override the number of epochs")
    args = parser.parse_args()
    config = dict(config)
    if args.epochs:
        config["epochs"] = args.epochs
    if config["epochs"] <= FROZEN_EPOCHS:
        raise SystemExit(f"epochs must be greater than {FROZEN_EPOCHS}.")
    arch = config["model"]
    out_dir, model_dir = ROOT / "outputs" / "classification" / arch, ROOT / "models" / "classification" / arch
    best_path, latest_path = model_dir / "best.pt", model_dir / "latest.pt"
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"\n=== {config['title']} ===")
    data, gray = load_data(("train", "validation"))
    describe(data, gray)
    model = build_model(arch, pretrained=True)
    params = count_parameters(model)
    print(f"Parameters: {params['total']:,} (backbone {params['backbone']:,}, head {params['head']:,})")

    ckpt = None
    if args.resume:
        if not latest_path.exists():
            raise SystemExit(f"Nothing to resume: {latest_path} not found.")
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=True)
        if ckpt["arch"] != arch or ckpt["classes"] != CLASSES or ckpt["img_size"] != IMG_SIZE:
            raise SystemExit("latest.pt does not match this model or the dataset settings.")
        if args.epochs and args.epochs != ckpt["config"]["epochs"]:
            raise SystemExit("--epochs cannot change when resuming (the learning-rate schedule depends on it).")
        config, runtime, profile = ckpt["config"], ckpt["runtime"], ckpt["profile"]
        RUNTIME.update(runtime)
        apply_runtime(model, RUNTIME)
        print(f"Resuming after epoch {ckpt['epoch']} of {config['epochs']} with runtime {runtime}.")
    else:
        if not args.check and not args.fresh and (best_path.exists() or latest_path.exists()):
            raise SystemExit(f"Results for {arch} already exist in {model_dir}. Use --resume to continue or --fresh to overwrite.")
        runtime, profile = profile_runtime(model, data, config)
        RUNTIME.update(runtime)
        apply_runtime(model, RUNTIME)

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.check:
        augmentation_preview(data, out_dir / "augmentation_check.png")
        probs = predict_probs(model, data["validation"]["x"][:EVAL_BATCH])
        print(f"\nForward check on {len(probs)} validation images: probabilities sum to 1 "
              f"(max deviation {abs(probs.sum(1) - 1).max():.1e}); untrained head, so the mean confidence is near "
              f"{probs.max(1).mean():.2f} (about 1/{len(CLASSES)} = {1 / len(CLASSES):.2f} is expected).")
        print(f"Saved {out_dir / 'augmentation_check.png'}. Look at it: the augmented scans must still look like plausible MRI slices.")
        print("Check finished; nothing was trained.")
        return
    model_dir.mkdir(parents=True, exist_ok=True)

    optimizer = make_optimizer(model, config)
    history, best_f1, best_epoch, start_epoch, elapsed_before = [], -1.0, 0, 0, 0.0
    if ckpt:
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        history, best_f1, best_epoch = ckpt["history"], ckpt["best_f1"], ckpt["best_epoch"]
        start_epoch, elapsed_before = ckpt["epoch"], ckpt["elapsed"]
    gen = torch.Generator().manual_seed(SEED + start_epoch)
    epochs, started = config["epochs"], time.perf_counter()
    finetune_times = []
    print(f"\nTraining {arch}: {FROZEN_EPOCHS} frozen epoch(s) then {epochs - FROZEN_EPOCHS} fine-tune epochs, "
          f"batch {config['batch_size']}. Best checkpoint = highest validation macro-F1. The test split is not loaded.\n")

    for epoch in range(start_epoch, epochs):
        phase = "frozen" if epoch < FROZEN_EPOCHS else "finetune"
        set_phase(model, phase)
        epoch_start = time.perf_counter()
        tr = train_epoch(model, data, optimizer, config, epoch, gen, phase)
        va = evaluate(model, data["validation"], desc=f"epoch {epoch + 1:02d}/{epochs} valid")
        seconds = time.perf_counter() - epoch_start
        row = {"epoch": epoch + 1, "phase": phase, "seconds": seconds, "lr_backbone": tr["lr_backbone"], "lr_head": tr["lr_head"],
               "train_loss": tr["loss"], "train_acc": tr["accuracy"], "train_macro_f1": tr["macro_f1"], "train_macro_auc": tr["macro_auc"],
               "val_loss": va["loss"], "val_acc": va["accuracy"], "val_macro_precision": va["macro_precision"],
               "val_macro_recall": va["macro_recall"], "val_macro_f1": va["macro_f1"], "val_macro_auc": va["macro_auc"], "val_ece": va["ece"]}
        history.append({k: (v if isinstance(v, str) else float(v)) for k, v in row.items()})
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        improved = va["macro_f1"] > best_f1 + 1e-6
        if improved:
            best_f1, best_epoch = va["macro_f1"], epoch + 1
            save_atomic({"model_state": model.state_dict(), "epoch": epoch + 1, "arch": arch, "classes": CLASSES, "img_size": IMG_SIZE,
                         "config": config, "val": {k: float(va[k]) for k in ("loss", "accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc", "ece")}},
                        best_path)
        elapsed = elapsed_before + time.perf_counter() - started
        save_atomic({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "epoch": epoch + 1, "arch": arch,
                     "classes": CLASSES, "img_size": IMG_SIZE, "config": config, "runtime": runtime, "profile": profile,
                     "history": history, "best_f1": float(best_f1), "best_epoch": int(best_epoch), "elapsed": float(elapsed)}, latest_path)
        if phase == "finetune":
            finetune_times.append(seconds)
        per_epoch = float(np.mean(finetune_times)) if finetune_times else profile["est_finetune_epoch_min"] * 60
        remaining = (epochs - epoch - 1) * per_epoch
        tqdm.write(f"epoch {epoch + 1:02d}/{epochs} [{phase:8s}] train loss {tr['loss']:.3f} acc {tr['accuracy']:.3f} | "
                   f"val loss {va['loss']:.3f} acc {va['accuracy']:.3f} P {va['macro_precision']:.3f} R {va['macro_recall']:.3f} "
                   f"F1 {va['macro_f1']:.3f} AUC {va['macro_auc']:.4f} ECE {va['ece']:.3f} | lr {tr['lr_head']:.1e} | "
                   f"{minutes(seconds)} | elapsed {minutes(elapsed)}, remaining about {minutes(remaining)}"
                   + (" | BEST, saved" if improved else ""))

    # ---- final reports from the best checkpoint
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state"])
    final = evaluate(model, data["validation"], desc="validation (best checkpoint)")
    pc = final["per_class"]
    table = pd.DataFrame({"precision": pc["precision"], "recall": pc["recall"], "f1": pc["f1"], "roc_auc": pc["auc"],
                          "support": pc["support"].astype(int)}, index=CLASSES)
    table.to_csv(out_dir / "per_class_val.csv")
    names = data["validation"]["names"]
    y_val, pred_val = data["validation"]["y"].numpy(), final["probs"].argmax(1)
    predictions = pd.DataFrame({"filename": names, "true": [CLASSES[i] for i in y_val], "pred": [CLASSES[i] for i in pred_val]})
    for c, name in enumerate(CLASSES):
        predictions[f"p_{name}"] = final["probs"][:, c]
    predictions.to_csv(out_dir / "val_predictions.csv", index=False)
    hist = pd.DataFrame(history)
    plot_curves(hist, best_epoch, out_dir / "curves.png")
    plot_confusion(final["confusion"], out_dir / "confusion_val.png", "validation")
    plot_roc(y_val, final["probs"], pc["auc"], out_dir / "roc_val.png")
    plot_reliability(final["bins"], final["ece"], out_dir / "reliability_val.png")
    total_minutes = (elapsed_before + time.perf_counter() - started) / 60
    summary = {"model": arch, "title": config["title"], "config": config, "runtime": runtime, "profile": profile, "parameters": params,
               "best_epoch": int(best_epoch), "epochs": epochs, "train_minutes": total_minutes,
               "validation_at_best": {k: float(final[k]) for k in ("loss", "accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc", "ece")},
               "per_class_validation": table.round(5).to_dict(orient="index"), "confusion_validation": final["confusion"].tolist(),
               "classes": CLASSES, "manifest_signature": signature(load_manifest()), "notes": NOTES, "test_split_used": False}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    print(f"\n=== {config['title']}: best epoch {best_epoch} of {epochs} (validation macro-F1 {best_f1:.4f}) ===")
    print(f"Validation at the best checkpoint: accuracy {final['accuracy']:.4f}, macro precision {final['macro_precision']:.4f}, "
          f"macro recall {final['macro_recall']:.4f}, macro F1 {final['macro_f1']:.4f}, macro ROC-AUC {final['macro_auc']:.4f}, "
          f"loss {final['loss']:.4f}, ECE {final['ece']:.4f}")
    print("\nPer class (validation):")
    print(table.round(4).to_string())
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(final["confusion"], index=CLASSES, columns=CLASSES).to_string())
    gap = hist.loc[hist["epoch"] == best_epoch, "train_acc"].iloc[0] - final["accuracy"]
    print(f"\nTrain accuracy minus validation accuracy at the best epoch: {gap:+.3f} (train is measured on augmented images)")
    print(f"Total training time: {total_minutes:.1f} min. Saved to {out_dir} and {model_dir}")


if __name__ == "__main__":
    raise SystemExit("Run one of the model files, for example: python -m src.classification.train_resnet18 --check")