"""Fine-tune the pretrained BraTS 2D U-Net on BRISC 2025 segmentation. Uses train + validation only.

    python -m src.segmentation.train --profile-only   # measure speed, print an estimate, train nothing
    python -m src.segmentation.train                  # new run (profiles first)
    python -m src.segmentation.train --resume         # continue after an interruption (last finished epoch)
    python -m src.segmentation.train --overwrite      # start again and replace previous results

Pipeline:
  0. Profile (fresh runs): times data loading and a training step for thread counts / channels-last (and bf16 only
     if the CPU supports it natively) and uses the fastest setting.
  1. Zero-shot check (cached): scores the pretrained model on validation with both possible skip-connection orders.
  2. Phase 1 'frozen': only the decoder trains.   3. Phase 2 'finetune': everything trains, early stopping.
  4. Re-scores the best checkpoint on validation and on a clean sample of the training set.
Speed: training uses CROP_SIZE x CROP_SIZE crops of the IMG_SIZE image (same pixel scale; most crops are placed
around the tumor). Validation and checkpoint selection always use FULL IMG_SIZE images. The test split is never loaded.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data.segmentation_dataset import BrainMRISegmentationDataset
from src.segmentation import unet

# ----------------------------------------------------------------------------- settings
SEED = 42
IMG_SIZE = 240                  # full-image size used for validation, evaluation and inference
CROP_SIZE = 160                 # training crop (set to IMG_SIZE to train on full images; 128 is faster still)
FOREGROUND_CROP_P = 0.8         # share of training crops placed around the tumor (the rest are random)
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
NUM_WORKERS = 2                 # data-loader processes; set to 0 if memory is tight or Windows gives problems
EPOCHS_FROZEN = 3
EPOCHS_FINETUNE = 12            # maximum; early stopping may end sooner
PATIENCE = 5                    # fine-tune epochs without improvement before stopping
MIN_DELTA = 0.001               # minimum validation Dice gain that counts as an improvement
LR_DECODER = 3e-4
LR_ENCODER = 5e-5               # fine-tune phase only
WEIGHT_DECAY = 1e-4
LR_FACTOR = 0.5
LR_PATIENCE = 2
THRESHOLD = 0.5
ZERO_SHOT_TIE = 0.01            # if both orders are within this Dice gap, use skip_first
PROBE_IMAGES = 100              # clean training images scored every epoch (fair train-vs-validation comparison)
BF16_MIN_SPEEDUP = 1.2          # bf16 is used only if natively supported AND at least this much faster

MODEL_DIR = unet.ROOT / "models" / "segmentation" / "finetuned_unet"
OUT_DIR = unet.ROOT / "outputs" / "segmentation" / "training"
BEST_PATH = MODEL_DIR / "best.pt"
LATEST_PATH = MODEL_DIR / "latest.pt"
ZERO_SHOT_PATH = OUT_DIR / "zero_shot.json"
PROFILE_PATH = OUT_DIR / "profile.json"
SETTINGS = {"seed": SEED, "img_size": IMG_SIZE, "crop_size": CROP_SIZE, "foreground_crop_p": FOREGROUND_CROP_P,
            "batch_size": BATCH_SIZE, "epochs_frozen": EPOCHS_FROZEN, "epochs_finetune_max": EPOCHS_FINETUNE,
            "patience": PATIENCE, "min_delta": MIN_DELTA, "lr_decoder": LR_DECODER, "lr_encoder": LR_ENCODER,
            "weight_decay": WEIGHT_DECAY, "lr_factor": LR_FACTOR, "lr_patience": LR_PATIENCE,
            "threshold": THRESHOLD, "probe_images": PROBE_IMAGES,
            "loss": "BCE-with-logits + soft Dice (per image)",
            "input": "grayscale 0-1, 512 -> 240 (antialiased bilinear); mask 512 -> 240 (area, >= 0.5)",
            "training": "random crops of the 240 px image; validation on full 240 px images"}

# chosen by the profile (or restored on --resume); used by every forward pass
RUNTIME = {"threads": max(1, (os.cpu_count() or 8) // 2), "channels_last": False, "bf16": False}

BAR_FORMAT = "{desc:<18}{percentage:3.0f}%|{bar:14}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}"


# ----------------------------------------------------------------------------- data helpers
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """512x512 batch from the dataset -> IMG_SIZE x IMG_SIZE (image: antialiased bilinear; mask: area, >= 0.5)."""
    x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False, antialias=True)
    y = (F.interpolate(y, size=(IMG_SIZE, IMG_SIZE), mode="area") >= 0.5).float()
    return x, y


def random_crops(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CROP_SIZE crops (same pixel scale). With probability FOREGROUND_CROP_P the crop is placed around the tumor."""
    if CROP_SIZE >= IMG_SIZE:
        return x, y
    size, limit = CROP_SIZE, IMG_SIZE - CROP_SIZE
    xs, ys = [], []
    for i in range(x.shape[0]):
        top = left = None
        if random.random() < FOREGROUND_CROP_P and bool(y[i].any()):
            rows = torch.nonzero(y[i, 0].any(dim=1)).flatten()
            cols = torch.nonzero(y[i, 0].any(dim=0)).flatten()
            centre_row, centre_col = int(rows[0] + rows[-1]) // 2, int(cols[0] + cols[-1]) // 2
            jitter = size // 4
            top = centre_row - size // 2 + random.randint(-jitter, jitter)
            left = centre_col - size // 2 + random.randint(-jitter, jitter)
        if top is None:
            top, left = random.randint(0, limit), random.randint(0, limit)
        top, left = min(max(top, 0), limit), min(max(left, 0), limit)
        xs.append(x[i, :, top:top + size, left:left + size])
        ys.append(y[i, :, top:top + size, left:left + size])
    return torch.stack(xs), torch.stack(ys)


def prepare_train(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return random_crops(*prepare(x, y))


def make_loader(dataset, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    generator = torch.Generator().manual_seed(SEED) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      persistent_workers=workers > 0, generator=generator)


def make_bar(loader, desc: str, leave: bool = True):
    return tqdm(loader, desc=desc, unit="batch", bar_format=BAR_FORMAT, leave=leave)


# ----------------------------------------------------------------------------- model helpers
def forward(model: torch.nn.Module, x: torch.Tensor, runtime: dict) -> torch.Tensor:
    if runtime["channels_last"]:
        x = x.contiguous(memory_format=torch.channels_last)
    if runtime["bf16"]:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return model(x).float()
    return model(x)


def build(order: str, pretrained: bool = True) -> unet.UNet:
    model = unet.build_model(pretrained=pretrained, concat_order=order)
    if RUNTIME["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    return model


def make_optimizer(model: unet.UNet, phase: str) -> torch.optim.Optimizer:
    decoder = [p for name in unet.DECODER_MODULES for p in getattr(model, name).parameters()]
    groups = [{"params": decoder, "lr": LR_DECODER}]
    if phase == "finetune":
        encoder = [p for name in unet.ENCODER_MODULES for p in getattr(model, name).parameters()]
        groups.append({"params": encoder, "lr": LR_ENCODER})
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def make_scheduler(optimizer: torch.optim.Optimizer):
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=LR_FACTOR, patience=LR_PATIENCE)


# ----------------------------------------------------------------------------- loss and metrics
def combined_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, y)
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (prob * y).sum(dims)
    dice = (2 * inter + 1.0) / (prob.sum(dims) + y.sum(dims) + 1.0)
    return bce + (1.0 - dice).mean()


def per_image_metrics(logits: torch.Tensor, y: torch.Tensor) -> tuple[dict, int]:
    """Per-image Dice, IoU, precision, recall at THRESHOLD, for images whose (resized) mask is not empty."""
    pred = (torch.sigmoid(logits) >= THRESHOLD).float()
    dims = (1, 2, 3)
    tp = (pred * y).sum(dims)
    fp = (pred * (1 - y)).sum(dims)
    fn = ((1 - pred) * y).sum(dims)
    valid = y.sum(dims) > 0
    n_pixels = y[0].numel()
    out = {"dice": 2 * tp / (2 * tp + fp + fn).clamp(min=1),
           "iou": tp / (tp + fp + fn).clamp(min=1),
           "precision": tp / (tp + fp).clamp(min=1),
           "recall": tp / (tp + fn).clamp(min=1),
           "empty_pred": (pred.sum(dims) == 0).float(),
           "pred_area": pred.sum(dims) / n_pixels,
           "true_area": y.sum(dims) / n_pixels}
    return {k: v[valid] for k, v in out.items()}, int((~valid).sum())


class Meter:
    def __init__(self) -> None:
        self.parts: dict[str, list] = {}
        self.loss_sum, self.n, self.n_empty_masks = 0.0, 0, 0
        self.dice_sum, self.dice_n = 0.0, 0

    def add(self, loss: float, logits: torch.Tensor, y: torch.Tensor) -> None:
        self.loss_sum += loss * len(y)
        self.n += len(y)
        metrics, empty = per_image_metrics(logits.detach(), y)
        self.n_empty_masks += empty
        self.dice_sum += float(metrics["dice"].sum())
        self.dice_n += len(metrics["dice"])
        for key, value in metrics.items():
            self.parts.setdefault(key, []).append(value)

    @property
    def running_dice(self) -> float:
        return self.dice_sum / max(self.dice_n, 1)

    def summary(self) -> dict:
        cat = {k: torch.cat(v) for k, v in self.parts.items()}
        return {"loss": self.loss_sum / max(self.n, 1), "dice": float(cat["dice"].mean()),
                "dice_median": float(cat["dice"].median()), "iou": float(cat["iou"].mean()),
                "precision": float(cat["precision"].mean()), "recall": float(cat["recall"].mean()),
                "empty_pred_rate": float(cat["empty_pred"].mean()),
                "pred_area": float(cat["pred_area"].mean()), "true_area": float(cat["true_area"].mean()),
                "n": self.n, "n_empty_masks": self.n_empty_masks}


# ----------------------------------------------------------------------------- training and evaluation
@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, desc: str = "evaluating", leave: bool = True) -> dict:
    """Full IMG_SIZE images, eval mode, no augmentation."""
    model.eval()
    meter, start, seen = Meter(), time.perf_counter(), 0
    bar = make_bar(loader, desc, leave)
    for x, y in bar:
        x, y = prepare(x, y)
        logits = forward(model, x, RUNTIME)
        meter.add(float(combined_loss(logits, y)), logits, y)
        seen += len(y)
        bar.set_postfix(loss=f"{meter.loss_sum / meter.n:.3f}", dice=f"{meter.running_dice:.3f}",
                        img_s=f"{seen / (time.perf_counter() - start):.1f}")
    out = meter.summary()
    out["seconds"] = time.perf_counter() - start
    return out


def train_epoch(model: torch.nn.Module, loader: DataLoader, optimizer, desc: str) -> dict:
    unet.train_mode(model)
    meter, start, seen = Meter(), time.perf_counter(), 0
    bar = make_bar(loader, desc)
    for x, y in bar:
        x, y = prepare_train(x, y)
        optimizer.zero_grad(set_to_none=True)
        logits = forward(model, x, RUNTIME)
        loss = combined_loss(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("The loss became NaN/inf. Lower LR_DECODER / LR_ENCODER at the top of the file.")
        loss.backward()
        optimizer.step()
        meter.add(loss.item(), logits, y)
        seen += len(y)
        bar.set_postfix(loss=f"{meter.loss_sum / meter.n:.3f}", dice=f"{meter.running_dice:.3f}",
                        img_s=f"{seen / (time.perf_counter() - start):.1f}")
    out = meter.summary()
    out["seconds"] = time.perf_counter() - start
    return out


# ----------------------------------------------------------------------------- profile
def bf16_supported() -> bool:
    for name in ("_is_avx512_bf16_supported", "_is_amx_tile_supported"):
        try:
            if getattr(torch.cpu, name)():
                return True
        except Exception:  # noqa: BLE001 - older PyTorch without these helpers
            pass
    return False


def time_train_step(cfg: dict, size: int, steps: int = 3) -> float:
    torch.set_num_threads(cfg["threads"])
    model = unet.build_model(pretrained=False)
    unet.set_phase(model, "finetune")
    if cfg["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    optimizer = make_optimizer(model, "finetune")
    unet.train_mode(model)
    x = torch.rand(BATCH_SIZE, 1, size, size)
    y = (torch.rand(BATCH_SIZE, 1, size, size) > 0.98).float()
    times = []
    for i in range(steps + 1):                       # the first step is a warm-up
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = combined_loss(forward(model, x, cfg), y)
        loss.backward()
        optimizer.step()
        if i > 0:
            times.append(time.perf_counter() - start)
    return float(np.median(times))


@torch.no_grad()
def time_eval_step(cfg: dict, size: int, batch: int, steps: int = 2) -> float:
    torch.set_num_threads(cfg["threads"])
    model = unet.build_model(pretrained=False)
    if cfg["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    x = torch.rand(batch, 1, size, size)
    times = []
    for i in range(steps + 1):
        start = time.perf_counter()
        forward(model, x, cfg)
        if i > 0:
            times.append(time.perf_counter() - start)
    return float(np.median(times))


def time_data_pipeline(train_ds, steps: int = 8, warmup: int = 3) -> tuple[float, float]:
    """(seconds waiting for a batch from the loader, seconds to resize + crop it), per batch."""
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    iterator = iter(loader)
    wait, prep = [], []
    for i in range(warmup + steps):
        t0 = time.perf_counter()
        x, y = next(iterator)
        t1 = time.perf_counter()
        prepare_train(x, y)
        t2 = time.perf_counter()
        if i >= warmup:
            wait.append(t1 - t0)
            prep.append(t2 - t1)
    del iterator, loader
    return float(np.mean(wait)), float(np.mean(prep))


def profile_pipeline(train_ds, n_val: int) -> dict:
    print("\n=== Profile: where does the time go? (a few seconds per row) ===")
    logical = os.cpu_count() or 4
    size = min(CROP_SIZE, IMG_SIZE)
    rows = []
    for threads in sorted({max(1, logical // 2), logical}):
        for channels_last in (False, True):
            cfg = {"threads": threads, "channels_last": channels_last, "bf16": False}
            try:
                seconds = time_train_step(cfg, size)
            except Exception as exc:  # noqa: BLE001
                print(f"threads={threads} channels_last={channels_last}: skipped ({type(exc).__name__}: {exc})")
                continue
            rows.append({**cfg, "seconds_per_step": seconds})
    if not rows:
        raise RuntimeError("Profiling failed for every configuration.")
    best = min(rows, key=lambda r: r["seconds_per_step"])
    chosen = {k: best[k] for k in ("threads", "channels_last", "bf16")}
    if bf16_supported():
        cfg = {**chosen, "bf16": True}
        try:
            seconds = time_train_step(cfg, size)
            rows.append({**cfg, "seconds_per_step": seconds})
            if best["seconds_per_step"] / seconds >= BF16_MIN_SPEEDUP:
                chosen, best = cfg, rows[-1]
        except Exception as exc:  # noqa: BLE001
            print(f"bf16 test failed ({type(exc).__name__}: {exc}); not used.")
        bf16_note = "bf16 natively supported; tested."
    else:
        bf16_note = "bf16 is not natively supported on this CPU, so it was not tried (emulation would be slower)."
    table = pd.DataFrame(rows)
    table["images_per_s"] = BATCH_SIZE / table["seconds_per_step"]
    table["seconds_per_step"] = table["seconds_per_step"].round(2)
    table["images_per_s"] = table["images_per_s"].round(2)
    print(f"Training step at batch {BATCH_SIZE}, {size}x{size} input:")
    print(table.to_string(index=False))
    print(bf16_note)
    print(f"Chosen: {chosen}")

    wait, prep = time_data_pipeline(train_ds)
    step = best["seconds_per_step"]
    eval_step = time_eval_step(chosen, IMG_SIZE, EVAL_BATCH_SIZE)
    n_train_batches = math.ceil(len(train_ds) / BATCH_SIZE)
    train_s = n_train_batches * (step + prep + max(0.0, wait - step))
    val_s = math.ceil(n_val / EVAL_BATCH_SIZE) * eval_step
    probe_s = math.ceil(PROBE_IMAGES / EVAL_BATCH_SIZE) * eval_step
    print(f"\nData loading: waiting for a batch {wait:.2f} s, resize + crop {prep:.2f} s "
          f"(a training step takes {step:.2f} s, so loading is "
          f"{'hidden behind' if wait < step else 'SLOWER than'} the compute)")
    print(f"Validation forward pass at {IMG_SIZE} px, batch {EVAL_BATCH_SIZE}: {eval_step:.2f} s")
    print(f"Estimated time per fine-tune epoch: {(train_s + val_s + probe_s) / 60:.1f} min "
          f"(training {train_s / 60:.1f}, validation {val_s / 60:.1f}, clean train sample {probe_s / 60:.1f}); "
          "frozen epochs are cheaper")
    report = {"configurations": rows, "chosen": chosen, "bf16_note": bf16_note, "loader_wait_s": wait,
              "resize_crop_s": prep, "train_step_s": step, "eval_step_s": eval_step,
              "estimated_epoch_minutes": round((train_s + val_s + probe_s) / 60, 1)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return chosen


# ----------------------------------------------------------------------------- zero-shot check
def show_zero_shot(results: dict) -> None:
    table = pd.DataFrame({o: {"mean Dice": r["dice"], "median Dice": r["dice_median"], "mean IoU": r["iou"],
                              "precision": r["precision"], "recall": r["recall"],
                              "empty predictions %": 100 * r["empty_pred_rate"],
                              "predicted tumor area %": 100 * r["pred_area"],
                              "true tumor area %": 100 * r["true_area"]} for o, r in results.items()}).T
    print(table.round(4).to_string())
    print(f"Validation masks that vanish when resized to {IMG_SIZE} px (excluded from the metrics): "
          f"{results['skip_first']['n_empty_masks']}")


def choose_order(results: dict) -> str:
    gap = results["skip_first"]["dice"] - results["up_first"]["dice"]
    if abs(gap) < ZERO_SHOT_TIE:
        print(f"Dice gap {gap:+.4f} is below {ZERO_SHOT_TIE}: too close to call, using skip_first (common convention).")
        return "skip_first"
    chosen = "skip_first" if gap > 0 else "up_first"
    print(f"Dice gap {gap:+.4f}: using {chosen}.")
    return chosen


def zero_shot_check(val_loader: DataLoader) -> tuple[dict, str]:
    print("\n=== Zero-shot check: which skip-connection order does the pretrained model expect? ===")
    if ZERO_SHOT_PATH.exists():
        cached = json.loads(ZERO_SHOT_PATH.read_text(encoding="utf-8"))
        if cached.get("img_size") == IMG_SIZE and cached.get("threshold") == THRESHOLD:
            print(f"(cached result from {ZERO_SHOT_PATH.name}; delete that file to recompute)")
            show_zero_shot(cached["results"])
            print(f"Using {cached['chosen']}.")
            return cached["results"], cached["chosen"]
    print("(pretrained BraTS weights, no training, whole validation set, threshold 0.5)")
    results = {}
    for order in unet.CONCAT_ORDERS:
        results[order] = {k: (round(float(v), 4) if isinstance(v, float) else v)
                          for k, v in evaluate(build(order), val_loader, desc=f"zero-shot {order}").items()}
    show_zero_shot(results)
    chosen = choose_order(results)
    print("Zero-shot scores can be low for both orders (different scan type and tumors than BraTS); "
          "what matters is the gap and whether the predicted area is sensible.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ZERO_SHOT_PATH.write_text(json.dumps({"img_size": IMG_SIZE, "threshold": THRESHOLD, "results": results,
                                          "chosen": chosen}, indent=2), encoding="utf-8")
    return results, chosen


# ----------------------------------------------------------------------------- saving, plotting, printing
def standard_state(model: torch.nn.Module) -> dict:
    """Weights in standard contiguous layout, so checkpoints load into any U-Net regardless of memory format."""
    return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}


def save_latest(model, optimizer, scheduler, phase, epoch, history, best_dice, best_epoch, bad_epochs, order,
                zero_shot) -> None:
    tmp = LATEST_PATH.with_name(LATEST_PATH.name + ".tmp")
    torch.save({"model_state": standard_state(model), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "optimizer_phase": phase, "epoch": epoch, "history": history, "best_dice": best_dice,
                "best_epoch": best_epoch, "bad_epochs": bad_epochs, "concat_order": order,
                "zero_shot": zero_shot, "settings": SETTINGS, "runtime": dict(RUNTIME)}, tmp)
    os.replace(tmp, LATEST_PATH)


def save_best(model, epoch: int, val: dict, order: str) -> None:
    torch.save({"model_state": standard_state(model), "concat_order": order, "img_size": IMG_SIZE,
                "crop_size_training": CROP_SIZE, "epoch": epoch, "val_dice": val["dice"],
                "threshold_used_for_selection": THRESHOLD, "settings": SETTINGS}, BEST_PATH)


def plot_curves(h: pd.DataFrame, best_epoch: int, path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    ep = h["epoch"]
    axes[0].plot(ep, h["train_loss"], marker="o", label="train (augmented crops)")
    if "probe_loss" in h:
        axes[0].plot(ep, h["probe_loss"], marker="o", label="train sample (clean)")
    axes[0].plot(ep, h["val_loss"], marker="o", label="validation")
    axes[0].set_title("loss (BCE + Dice)")
    axes[1].plot(ep, h["train_dice"], marker="o", linestyle=":", label="train (augmented crops)")
    if "probe_dice" in h:
        axes[1].plot(ep, h["probe_dice"], marker="o", label="train sample (clean)")
    axes[1].plot(ep, h["val_dice"], marker="o", label="validation mean")
    axes[1].plot(ep, h["val_dice_median"], marker="o", linestyle="--", label="validation median")
    if best_epoch in set(ep):
        axes[1].scatter([best_epoch], [h.loc[h["epoch"] == best_epoch, "val_dice"].iloc[0]], marker="*", s=160,
                        color="tab:red", zorder=5, label=f"best (epoch {best_epoch})")
    axes[1].set_title("Dice")
    for col, label in (("val_iou", "IoU"), ("val_precision", "precision"), ("val_recall", "recall")):
        axes[2].plot(ep, h[col], marker="o", label=label)
    axes[2].set_title("validation, per-image means")
    axes[3].plot(ep, h["lr_decoder"], marker="o", label="decoder")
    axes[3].plot(ep, h["lr_encoder"].replace(0, np.nan), marker="o", label="encoder")
    axes[3].set_yscale("log")
    axes[3].set_title("learning rate")
    for ax in axes:
        ax.axvline(EPOCHS_FROZEN + 0.5, color="grey", linestyle="--")
        ax.set_xlabel("epoch (dashed line: whole network unfrozen)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fmt_minutes(minutes: float) -> str:
    return f"{int(minutes // 60)} h {int(minutes % 60):02d} min" if minutes >= 60 else f"{minutes:.0f} min"


def print_epoch_summary(epoch, total, phase, tr, probe, va, parts, status, lrs, remaining_min) -> None:
    print(f"\nEpoch {epoch}/{total} [{phase}]  {sum(parts.values()) / 60:.1f} min "
          f"(training {parts['train'] / 60:.1f}, clean train sample {parts['probe'] / 60:.1f}, "
          f"validation {parts['val'] / 60:.1f})")
    print(f"  {'':<28}{'loss':>7}{'Dice':>8}{'median':>8}{'IoU':>8}{'prec.':>8}{'recall':>8}")
    for name, r in (("train (augmented crops)", tr), ("train sample (clean, full)", probe),
                    ("validation (full images)", va)):
        print(f"  {name:<28}{r['loss']:>7.3f}{r['dice']:>8.3f}{r['dice_median']:>8.3f}{r['iou']:>8.3f}"
              f"{r['precision']:>8.3f}{r['recall']:>8.3f}")
    print(f"  checkpoint: {status}")
    print(f"  learning rate: decoder {lrs[0]:.1e}" + (f", encoder {lrs[1]:.1e}" if len(lrs) > 1 else "")
          + "   latest.pt saved")
    if remaining_min > 0:
        print(f"  at most ~{fmt_minutes(remaining_min)} left (less if early stopping triggers)")


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the pretrained BraTS U-Net on BRISC segmentation")
    parser.add_argument("--resume", action="store_true", help="continue from models/segmentation/finetuned_unet/latest.pt")
    parser.add_argument("--overwrite", action="store_true", help="start again, replacing previous results")
    parser.add_argument("--profile-only", action="store_true", help="measure speed and print an estimate; train nothing")
    cli = parser.parse_args()
    if cli.resume and cli.overwrite:
        raise SystemExit("Use either --resume or --overwrite, not both.")
    if not cli.profile_only:
        if not cli.resume and not cli.overwrite and (BEST_PATH.exists() or LATEST_PATH.exists()):
            raise SystemExit(f"{MODEL_DIR} already holds a run. Use --resume to continue it or --overwrite to replace it.")
        if cli.resume and not LATEST_PATH.exists():
            raise SystemExit(f"Nothing to resume: {LATEST_PATH} does not exist.")

    started = time.perf_counter()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)

    print("\n=== Data (train and validation only; the test split is never loaded) ===")
    train_ds = BrainMRISegmentationDataset(split="train", augment=True)
    val_ds = BrainMRISegmentationDataset(split="validation", augment=False)
    print(f"train {len(train_ds)} images, validation {len(val_ds)} images, batch size {BATCH_SIZE}; "
          f"training on {min(CROP_SIZE, IMG_SIZE)} px crops of {IMG_SIZE} px images, validation on full {IMG_SIZE} px")

    if cli.profile_only:
        profile_pipeline(train_ds, len(val_ds))
        print("\nProfile only: nothing was trained or saved besides outputs/segmentation/training/profile.json.")
        return

    saved = None
    if cli.resume:
        saved = torch.load(LATEST_PATH, map_location="cpu", weights_only=True)
        RUNTIME.update(saved.get("runtime") or RUNTIME)
        print(f"\nRuntime restored from the checkpoint: {RUNTIME}")
    else:
        RUNTIME.update(profile_pipeline(train_ds, len(val_ds)))
    torch.set_num_threads(RUNTIME["threads"])

    train_loader = make_loader(train_ds, BATCH_SIZE, shuffle=True, workers=NUM_WORKERS)
    val_loader = make_loader(val_ds, EVAL_BATCH_SIZE, shuffle=False, workers=NUM_WORKERS)
    train_clean = BrainMRISegmentationDataset(split="train", augment=False)
    probe_idx = np.random.default_rng(SEED).choice(len(train_clean), size=PROBE_IMAGES, replace=False).tolist()
    probe_loader = make_loader(Subset(train_clean, probe_idx), EVAL_BATCH_SIZE, shuffle=False, workers=0)

    if saved is not None:
        order, zero_shot = saved["concat_order"], saved["zero_shot"]
        history, best_dice, best_epoch = saved["history"], saved["best_dice"], saved["best_epoch"]
        bad_epochs, epoch = saved["bad_epochs"], saved["epoch"]
        print(f"Resuming after epoch {epoch} (best so far: epoch {best_epoch}, Dice {best_dice:.4f}); "
              f"skip-connection order: {order}")
    else:
        zero_shot, order = zero_shot_check(val_loader)
        history, best_dice, best_epoch, bad_epochs, epoch = [], -1.0, 0, 0, 0

    model = build(order, pretrained=True)
    if saved is not None:
        model.load_state_dict(saved["model_state"])

    total_epochs = EPOCHS_FROZEN + EPOCHS_FINETUNE
    current_phase, optimizer, scheduler, stopped_early = None, None, None, False
    epoch_seconds: list[float] = []
    try:
        while epoch < total_epochs:
            phase = "frozen" if epoch < EPOCHS_FROZEN else "finetune"
            if phase != current_phase:
                unet.set_phase(model, phase)
                optimizer = make_optimizer(model, phase)
                scheduler = make_scheduler(optimizer) if phase == "finetune" else None
                if saved is not None and saved["optimizer_phase"] == phase:
                    optimizer.load_state_dict(saved["optimizer_state"])
                    if scheduler is not None and saved["scheduler_state"] is not None:
                        scheduler.load_state_dict(saved["scheduler_state"])
                saved, current_phase = None, phase
                trainable, total = unet.count_parameters(model)
                print(f"\nPhase '{phase}': training {trainable:,} of {total:,} parameters")

            epoch += 1
            lrs = [g["lr"] for g in optimizer.param_groups]
            tr = train_epoch(model, train_loader, optimizer, f"train {epoch}/{total_epochs}")
            probe = evaluate(model, probe_loader, desc=f"train sample {epoch}", leave=False)
            va = evaluate(model, val_loader, desc=f"validation {epoch}/{total_epochs}")
            if scheduler is not None:
                scheduler.step(va["dice"])

            previous_best, previous_epoch = best_dice, best_epoch
            improved = va["dice"] > best_dice + MIN_DELTA
            if improved:
                best_dice, best_epoch, bad_epochs = va["dice"], epoch, 0
                save_best(model, epoch, va, order)
                status = (f"best.pt UPDATED (validation Dice {va['dice']:.4f}"
                          + (f", previous best {previous_best:.4f} at epoch {previous_epoch})" if previous_epoch
                             else ", first checkpoint)"))
            else:
                if phase == "finetune":
                    bad_epochs += 1
                status = (f"best.pt unchanged (best Dice {best_dice:.4f} at epoch {best_epoch})"
                          + (f"; epochs without improvement {bad_epochs}/{PATIENCE}" if phase == "finetune"
                             else "; early stopping starts in the fine-tune phase"))

            parts = {"train": tr["seconds"], "probe": probe["seconds"], "val": va["seconds"]}
            epoch_seconds.append(sum(parts.values()))
            history.append({
                "epoch": epoch, "phase": phase,
                "train_loss": tr["loss"], "train_dice": tr["dice"],
                "probe_loss": probe["loss"], "probe_dice": probe["dice"], "probe_dice_median": probe["dice_median"],
                "probe_iou": probe["iou"], "probe_precision": probe["precision"], "probe_recall": probe["recall"],
                "val_loss": va["loss"], "val_dice": va["dice"], "val_dice_median": va["dice_median"],
                "val_iou": va["iou"], "val_precision": va["precision"], "val_recall": va["recall"],
                "val_empty_pred_rate": va["empty_pred_rate"], "val_pred_area": va["pred_area"],
                "lr_decoder": float(lrs[0]), "lr_encoder": float(lrs[1]) if len(lrs) > 1 else 0.0,
                "train_seconds": parts["train"], "probe_seconds": parts["probe"], "val_seconds": parts["val"]})
            pd.DataFrame(history).to_csv(OUT_DIR / "history.csv", index=False)
            plot_curves(pd.DataFrame(history), best_epoch, OUT_DIR / "curves.png")
            save_latest(model, optimizer, scheduler, phase, epoch, history, best_dice, best_epoch, bad_epochs, order,
                        zero_shot)

            remaining = (total_epochs - epoch) * float(np.mean(epoch_seconds[-3:])) / 60
            print_epoch_summary(epoch, total_epochs, phase, tr, probe, va, parts, status, lrs, remaining)
            if phase == "finetune" and bad_epochs >= PATIENCE:
                stopped_early = True
                print(f"\nEarly stopping: no validation Dice improvement for {PATIENCE} fine-tune epochs.")
                break
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted. Everything up to the last finished epoch is saved; "
                         "continue with: python -m src.segmentation.train --resume")

    # ---- final clean evaluation of the best checkpoint
    print("\n=== Best checkpoint: clean re-evaluation (eval mode, no augmentation, full images) ===")
    best = torch.load(BEST_PATH, map_location="cpu", weights_only=True)
    final_model = build(best["concat_order"], pretrained=False)
    final_model.load_state_dict(best["model_state"])
    final_model.eval()
    val = evaluate(final_model, val_loader, desc="final validation")
    sample = np.random.default_rng(SEED).choice(len(train_clean), size=len(val_ds), replace=False).tolist()
    train_scores = evaluate(final_model, make_loader(Subset(train_clean, sample), EVAL_BATCH_SIZE, False, 0),
                            desc="final train sample")
    print(f"Best epoch {best['epoch']}, skip-connection order {best['concat_order']}, threshold {THRESHOLD}")
    table = pd.DataFrame({f"train ({len(val_ds)} random images, no augmentation)": train_scores,
                          "validation": val}).T[["loss", "dice", "dice_median", "iou", "precision", "recall",
                                                   "empty_pred_rate", "pred_area", "true_area"]]
    print(table.round(4).to_string())
    print("\nzero-shot (before training), mean Dice on validation: " +
          ", ".join(f"{o} {r['dice']:.4f}" for o, r in zero_shot.items()))
    print(f"fine-tuned best, mean Dice on validation: {val['dice']:.4f}")
    print("Dice is the main score. The threshold 0.5 is provisional; evaluate.py chooses it on validation. "
          "Image-level split: images from one patient may appear on both sides, so scores are optimistic.")

    minutes = (time.perf_counter() - started) / 60
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8")) if PROFILE_PATH.exists() else None
    (OUT_DIR / "summary.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": SETTINGS, "runtime": RUNTIME,
        "concat_order": best["concat_order"], "zero_shot_validation": zero_shot, "best_epoch": int(best["epoch"]),
        "epochs_run": epoch, "stopped_early": stopped_early,
        "validation": {k: float(v) for k, v in val.items()},
        "train_sample_no_augmentation": {k: float(v) for k, v in train_scores.items()},
        "profile": profile, "minutes_this_session": round(minutes, 1), "python": platform.python_version(),
        "torch": torch.__version__, "test_split_used": False}, indent=2), encoding="utf-8")
    print(f"\nSaved to {MODEL_DIR}: best.pt, latest.pt")
    print(f"Saved to {OUT_DIR}: history.csv, curves.png, summary.json, profile.json, zero_shot.json")
    print(f"Time this session: {minutes:.0f} min")


if __name__ == "__main__":
    main()