"""Fine-tune a U-Net++ (ImageNet-pretrained encoder) on BRISC 2025 segmentation. Uses train + validation only.

    python -m src.segmentation.train_unetpp --profile-only   # measure speed, print an estimate, train nothing
    python -m src.segmentation.train_unetpp                  # new run (profiles first)
    python -m src.segmentation.train_unetpp --resume         # continue after an interruption (last finished epoch)
    python -m src.segmentation.train_unetpp --overwrite      # start again and replace previous results

Pipeline:
  0. Profile (fresh runs): times data loading and a training step for thread counts / channels-last (and bf16 only
     if the CPU supports it natively) and uses the fastest setting.
  1. Phase 'frozen' (1 epoch): only the decoder trains.
  2. Phase 'finetune': the whole network trains; cosine learning-rate decay; early stopping on validation Dice.
  3. Re-scores the best checkpoint on validation and on a clean sample of the training set, and compares with the
     baseline U-Net (outputs/segmentation/training/summary.json) using the adoption rule printed at the end.
Speed: training uses CROP_SIZE x CROP_SIZE crops of the IMG_SIZE image (same pixel scale; most crops are placed
around the tumor). Validation and checkpoint selection always use FULL IMG_SIZE images. The test split is never loaded.
Results go to models/segmentation/unetpp_<encoder>/ and outputs/segmentation/training_unetpp/ so the U-Net baseline
is not touched.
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
from src.segmentation import unetpp

# ----------------------------------------------------------------------------- settings
SEED = 42
IMG_SIZE = 240                  # full-image size used for validation, evaluation and inference (divisible by 16)
CROP_SIZE = 160                 # training crop (divisible by 16; set to IMG_SIZE to train on full images)
FOREGROUND_CROP_P = 0.8         # share of training crops placed around the tumor (the rest are random)
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 16
NUM_WORKERS = 2                 # data-loader processes; set to 0 if memory is tight or Windows gives problems
ENCODER_NAME = "resnet18"       # "mobilenet_v2" is about 2x faster per epoch but smaller (quality not measured)
DECODER_CHANNELS = (128, 64, 32, 16)
EPOCHS_FROZEN = 1
EPOCHS_FINETUNE = 19            # maximum; early stopping may end sooner
PATIENCE = 6                    # fine-tune epochs without improvement before stopping
MIN_DELTA = 0.001               # minimum validation Dice gain that counts as an improvement
LR_DECODER = 1e-3               # the decoder starts from random weights
LR_ENCODER = 2e-4               # fine-tune phase only (pretrained encoder)
LR_MIN = 1e-6                   # cosine decay target
WEIGHT_DECAY = 1e-4
THRESHOLD = 0.5
PROBE_IMAGES = 100              # clean training images scored every epoch (fair train-vs-validation comparison)
BF16_MIN_SPEEDUP = 1.2          # bf16 is used only if natively supported AND at least this much faster
ADOPT_MARGIN = 0.01             # U-Net++ replaces the baseline U-Net only if validation Dice is higher by this much

SPEC = unetpp.model_spec(ENCODER_NAME, DECODER_CHANNELS)
MODEL_DIR = unetpp.ROOT / "models" / "segmentation" / f"unetpp_{ENCODER_NAME}"
OUT_DIR = unetpp.ROOT / "outputs" / "segmentation" / "training_unetpp"
BEST_PATH = MODEL_DIR / "best.pt"
LATEST_PATH = MODEL_DIR / "latest.pt"
PROFILE_PATH = OUT_DIR / "profile.json"
BASELINE_SUMMARY = unetpp.ROOT / "outputs" / "segmentation" / "training" / "summary.json"
SETTINGS = {"seed": SEED, "img_size": IMG_SIZE, "crop_size": CROP_SIZE, "foreground_crop_p": FOREGROUND_CROP_P,
            "batch_size": BATCH_SIZE, "encoder": ENCODER_NAME, "decoder_channels": list(DECODER_CHANNELS),
            "epochs_frozen": EPOCHS_FROZEN, "epochs_finetune_max": EPOCHS_FINETUNE, "patience": PATIENCE,
            "min_delta": MIN_DELTA, "lr_decoder": LR_DECODER, "lr_encoder": LR_ENCODER, "lr_min": LR_MIN,
            "lr_schedule": "constant in the frozen phase, cosine decay over the fine-tune phase",
            "weight_decay": WEIGHT_DECAY, "threshold": THRESHOLD, "probe_images": PROBE_IMAGES,
            "loss": "BCE-with-logits + soft Dice (per image)",
            "input": "grayscale 0-1, 512 -> 240 (antialiased bilinear); mask 512 -> 240 (area, >= 0.5); "
                     "ImageNet-style normalisation inside the model",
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


def build(pretrained: bool) -> unetpp.UNetPP:
    model = unetpp.build_from_spec(SPEC, pretrained=pretrained)
    if RUNTIME["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    return model


def make_optimizer(model: unetpp.UNetPP, phase: str) -> torch.optim.Optimizer:
    groups = [{"params": unetpp.decoder_parameters(model), "lr": LR_DECODER}]
    if phase == "finetune":
        groups.append({"params": unetpp.encoder_parameters(model), "lr": LR_ENCODER})
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def make_scheduler(optimizer: torch.optim.Optimizer):
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_FINETUNE, eta_min=LR_MIN)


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
    unetpp.train_mode(model)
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
    model = unetpp.build_from_spec(SPEC, pretrained=False)
    unetpp.set_phase(model, "finetune")
    if cfg["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    optimizer = make_optimizer(model, "finetune")
    unetpp.train_mode(model)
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
    model = unetpp.build_from_spec(SPEC, pretrained=False)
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
    table["images_per_s"] = (BATCH_SIZE / table["seconds_per_step"]).round(2)
    table["seconds_per_step"] = table["seconds_per_step"].round(2)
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
          "the frozen epoch is cheaper")
    report = {"configurations": rows, "chosen": chosen, "bf16_note": bf16_note, "loader_wait_s": wait,
              "resize_crop_s": prep, "train_step_s": step, "eval_step_s": eval_step,
              "estimated_epoch_minutes": round((train_s + val_s + probe_s) / 60, 1)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROFILE_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return chosen


# ----------------------------------------------------------------------------- saving, plotting, printing
def standard_state(model: torch.nn.Module) -> dict:
    """Weights in standard contiguous layout, so checkpoints load into any model regardless of memory format."""
    return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}


def save_latest(model, optimizer, scheduler, phase, epoch, history, best_dice, best_epoch, bad_epochs) -> None:
    tmp = LATEST_PATH.with_name(LATEST_PATH.name + ".tmp")
    torch.save({"model_state": standard_state(model), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "optimizer_phase": phase, "epoch": epoch, "history": history, "best_dice": best_dice,
                "best_epoch": best_epoch, "bad_epochs": bad_epochs, "spec": SPEC, "settings": SETTINGS,
                "runtime": dict(RUNTIME)}, tmp)
    os.replace(tmp, LATEST_PATH)


def save_best(model, epoch: int, val: dict) -> None:
    torch.save({"model_state": standard_state(model), "spec": SPEC, "architecture": "unetpp", "img_size": IMG_SIZE,
                "crop_size_training": CROP_SIZE, "epoch": epoch, "val_dice": val["dice"],
                "threshold_used_for_selection": THRESHOLD, "settings": SETTINGS}, BEST_PATH)


def plot_curves(h: pd.DataFrame, best_epoch: int, path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    ep = h["epoch"]
    axes[0].plot(ep, h["train_loss"], marker="o", label="train (augmented crops)")
    axes[0].plot(ep, h["probe_loss"], marker="o", label="train sample (clean)")
    axes[0].plot(ep, h["val_loss"], marker="o", label="validation")
    axes[0].set_title("loss (BCE + Dice)")
    axes[1].plot(ep, h["train_dice"], marker="o", linestyle=":", label="train (augmented crops)")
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


def baseline_validation_dice() -> float | None:
    try:
        return float(json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))["validation"]["dice"])
    except Exception:  # noqa: BLE001 - the baseline summary is optional
        return None


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a U-Net++ on BRISC segmentation")
    parser.add_argument("--resume", action="store_true", help=f"continue from {LATEST_PATH}")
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
    print(f"Model: U-Net++ with a {ENCODER_NAME} encoder, decoder channels {list(DECODER_CHANNELS)}")

    if cli.profile_only:
        profile_pipeline(train_ds, len(val_ds))
        print(f"\nProfile only: nothing was trained or saved besides {PROFILE_PATH}.")
        return

    saved = None
    if cli.resume:
        saved = torch.load(LATEST_PATH, map_location="cpu", weights_only=True)
        if saved.get("spec") != SPEC:
            raise SystemExit("The checkpoint was made with different model settings than this file. "
                             "Restore the settings, or start again with --overwrite.")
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
        history, best_dice, best_epoch = saved["history"], saved["best_dice"], saved["best_epoch"]
        bad_epochs, epoch = saved["bad_epochs"], saved["epoch"]
        print(f"Resuming after epoch {epoch} (best so far: epoch {best_epoch}, Dice {best_dice:.4f})")
        model = build(pretrained=False)
        model.load_state_dict(saved["model_state"])
    else:
        history, best_dice, best_epoch, bad_epochs, epoch = [], -1.0, 0, 0, 0
        print("\nLoading the ImageNet-pretrained encoder (downloads the weights the first time; needs internet)...")
        try:
            model = build(pretrained=True)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"Could not load the pretrained encoder ({type(exc).__name__}: {exc}). "
                             "Check your internet connection and try again.")

    total_epochs = EPOCHS_FROZEN + EPOCHS_FINETUNE
    current_phase, optimizer, scheduler, stopped_early = None, None, None, False
    epoch_seconds: list[float] = []
    try:
        while epoch < total_epochs:
            phase = "frozen" if epoch < EPOCHS_FROZEN else "finetune"
            if phase != current_phase:
                unetpp.set_phase(model, phase)
                optimizer = make_optimizer(model, phase)
                scheduler = make_scheduler(optimizer) if phase == "finetune" else None
                if saved is not None and saved["optimizer_phase"] == phase:
                    optimizer.load_state_dict(saved["optimizer_state"])
                    if scheduler is not None and saved["scheduler_state"] is not None:
                        scheduler.load_state_dict(saved["scheduler_state"])
                saved, current_phase = None, phase
                trainable, total = unetpp.count_parameters(model)
                print(f"\nPhase '{phase}': training {trainable:,} of {total:,} parameters")

            epoch += 1
            lrs = [g["lr"] for g in optimizer.param_groups]
            tr = train_epoch(model, train_loader, optimizer, f"train {epoch}/{total_epochs}")
            probe = evaluate(model, probe_loader, desc=f"train sample {epoch}", leave=False)
            va = evaluate(model, val_loader, desc=f"validation {epoch}/{total_epochs}")
            if scheduler is not None:
                scheduler.step()

            previous_best, previous_epoch = best_dice, best_epoch
            improved = va["dice"] > best_dice + MIN_DELTA
            if improved:
                best_dice, best_epoch, bad_epochs = va["dice"], epoch, 0
                save_best(model, epoch, va)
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
            save_latest(model, optimizer, scheduler, phase, epoch, history, best_dice, best_epoch, bad_epochs)

            remaining = (total_epochs - epoch) * float(np.mean(epoch_seconds[-3:])) / 60
            print_epoch_summary(epoch, total_epochs, phase, tr, probe, va, parts, status, lrs, remaining)
            if phase == "finetune" and bad_epochs >= PATIENCE:
                stopped_early = True
                print(f"\nEarly stopping: no validation Dice improvement for {PATIENCE} fine-tune epochs.")
                break
    except KeyboardInterrupt:
        raise SystemExit(f"\nInterrupted. Everything up to the last finished epoch is saved; "
                         f"continue with: python -m src.segmentation.train_unetpp --resume")

    # ---- final clean evaluation of the best checkpoint
    print("\n=== Best checkpoint: clean re-evaluation (eval mode, no augmentation, full images) ===")
    best = torch.load(BEST_PATH, map_location="cpu", weights_only=True)
    final_model = build(pretrained=False)
    final_model.load_state_dict(best["model_state"])
    final_model.eval()
    val = evaluate(final_model, val_loader, desc="final validation")
    sample = np.random.default_rng(SEED).choice(len(train_clean), size=len(val_ds), replace=False).tolist()
    train_scores = evaluate(final_model, make_loader(Subset(train_clean, sample), EVAL_BATCH_SIZE, False, 0),
                            desc="final train sample")
    print(f"Best epoch {best['epoch']}, threshold {THRESHOLD}")
    table = pd.DataFrame({f"train ({len(val_ds)} random images, no augmentation)": train_scores,
                          "validation": val}).T[["loss", "dice", "dice_median", "iou", "precision", "recall",
                                                   "empty_pred_rate", "pred_area", "true_area"]]
    print(table.round(4).to_string())

    baseline = baseline_validation_dice()
    print("\n=== Comparison with the baseline U-Net (validation, threshold 0.5) ===")
    if baseline is None:
        print(f"(baseline summary not found at {BASELINE_SUMMARY})")
    else:
        needed = baseline + ADOPT_MARGIN
        print(f"baseline U-Net validation Dice: {baseline:.4f}")
        print(f"U-Net++ ({ENCODER_NAME}) validation Dice: {val['dice']:.4f}   (difference {val['dice'] - baseline:+.4f})")
        print(f"Adoption rule, fixed in advance: U-Net++ replaces the U-Net only if validation Dice >= {needed:.4f}. "
              f"Rule {'MET' if val['dice'] >= needed else 'NOT met'}.")
        print("Caveats: both models chose their checkpoint on this validation set, so both scores are slightly "
              "optimistic; the U-Net had only 15 epochs, so part of any gain may come from more training.")
    print("\nDice is the main score. The threshold 0.5 is provisional; evaluate.py chooses it on validation. "
          "Image-level split: images from one patient may appear on both sides, so scores are optimistic.")

    minutes = (time.perf_counter() - started) / 60
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8")) if PROFILE_PATH.exists() else None
    (OUT_DIR / "summary.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": SETTINGS, "model_spec": SPEC, "runtime": RUNTIME,
        "best_epoch": int(best["epoch"]), "epochs_run": epoch, "stopped_early": stopped_early,
        "validation": {k: float(v) for k, v in val.items()},
        "train_sample_no_augmentation": {k: float(v) for k, v in train_scores.items()},
        "baseline_unet_validation_dice": baseline, "adoption_margin": ADOPT_MARGIN,
        "profile": profile, "minutes_this_session": round(minutes, 1), "python": platform.python_version(),
        "torch": torch.__version__, "test_split_used": False}, indent=2), encoding="utf-8")
    print(f"\nSaved to {MODEL_DIR}: best.pt, latest.pt")
    print(f"Saved to {OUT_DIR}: history.csv, curves.png, summary.json, profile.json")
    print(f"Time this session: {minutes:.0f} min")


if __name__ == "__main__":
    main()