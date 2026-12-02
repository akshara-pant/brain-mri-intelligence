"""U-Net++ for BRISC segmentation (segmentation_models_pytorch, ImageNet-pretrained encoder).

    python -m src.segmentation.unetpp                      # fast self-check, no downloads
    python -m src.segmentation.unetpp --check-pretrained   # also downloads/loads the ImageNet encoder weights
    python -m src.segmentation.unetpp --benchmark          # speed comparison with the current U-Net (a few minutes)

Design: encoder_depth = 4 (input sizes must be divisible by 16, so 240 and 160 px work); 1 input channel (the
library adapts the pretrained first convolution); 1 output channel = LOGITS (apply sigmoid yourself).
Callers pass grayscale images in [0, 1]; the ImageNet-style normalisation is part of the model, so every consumer
(training, evaluation, the app) is consistent. Checkpoints store `model_spec(...)`, which `build_from_spec` rebuilds.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

try:
    import segmentation_models_pytorch as smp
except ImportError as exc:  # pragma: no cover
    raise SystemExit("segmentation_models_pytorch is not installed. In your .venv run:\n"
                     "    pip install segmentation-models-pytorch") from exc

ROOT = Path(__file__).resolve().parents[2]
ENCODER_DEPTH = 4
DEFAULT_ENCODER = "resnet18"
DEFAULT_DECODER_CHANNELS = (128, 64, 32, 16)
INPUT_MEAN = 0.449          # mean of the ImageNet RGB means; used for grayscale input
INPUT_STD = 0.226           # mean of the ImageNet RGB standard deviations


def model_spec(encoder_name: str = DEFAULT_ENCODER, decoder_channels=DEFAULT_DECODER_CHANNELS) -> dict:
    """Everything needed to rebuild the architecture; stored in checkpoints."""
    return {"architecture": "unetpp", "encoder_name": encoder_name, "encoder_depth": ENCODER_DEPTH,
            "decoder_channels": [int(c) for c in decoder_channels], "in_channels": 1, "classes": 1,
            "input_mean": INPUT_MEAN, "input_std": INPUT_STD}


class UNetPP(nn.Module):
    """smp U-Net++ with the input normalisation built in. Input: (B, 1, H, W) in [0, 1]. Output: logits."""

    def __init__(self, spec: dict, pretrained: bool) -> None:
        super().__init__()
        self.register_buffer("input_mean", torch.tensor(float(spec["input_mean"])).view(1, 1, 1, 1))
        self.register_buffer("input_std", torch.tensor(float(spec["input_std"])).view(1, 1, 1, 1))
        self.net = smp.UnetPlusPlus(encoder_name=spec["encoder_name"], encoder_depth=spec["encoder_depth"],
                                    encoder_weights="imagenet" if pretrained else None,
                                    decoder_channels=tuple(spec["decoder_channels"]),
                                    in_channels=spec["in_channels"], classes=spec["classes"], activation=None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.input_mean) / self.input_std)


def build_from_spec(spec: dict, pretrained: bool = False) -> UNetPP:
    return UNetPP(spec, pretrained)


def build_model(encoder_name: str = DEFAULT_ENCODER, decoder_channels=DEFAULT_DECODER_CHANNELS,
                pretrained: bool = True) -> UNetPP:
    """pretrained=True downloads the ImageNet encoder weights the first time (needs internet)."""
    return build_from_spec(model_spec(encoder_name, decoder_channels), pretrained)


def encoder_parameters(model: UNetPP) -> list:
    return list(model.net.encoder.parameters())


def decoder_parameters(model: UNetPP) -> list:
    """Decoder and output head: every parameter that is not in the encoder."""
    encoder_ids = {id(p) for p in encoder_parameters(model)}
    return [p for p in model.parameters() if id(p) not in encoder_ids]


def set_phase(model: UNetPP, phase: str) -> None:
    """'frozen': only the decoder and the output head train. 'finetune': everything trains."""
    if phase not in ("frozen", "finetune"):
        raise ValueError("phase must be 'frozen' or 'finetune'")
    for param in model.parameters():
        param.requires_grad = True
    if phase == "frozen":
        for param in encoder_parameters(model):
            param.requires_grad = False


def train_mode(model: nn.Module) -> None:
    """Training mode, except BatchNorm layers whose parameters are frozen: they keep their pretrained statistics."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in module.parameters(recurse=False)):
                module.eval()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- self-check and benchmark
def time_train_step(model: nn.Module, size: int = 160, batch: int = 8, steps: int = 3) -> float:
    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    x = torch.rand(batch, 1, size, size)
    y = (torch.rand(batch, 1, size, size) > 0.98).float()
    times = []
    for i in range(steps + 1):                       # first step is a warm-up
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        optimizer.step()
        if i > 0:
            times.append(time.perf_counter() - start)
    return float(np.median(times))


@torch.no_grad()
def time_eval_step(model: nn.Module, size: int = 240, batch: int = 16, steps: int = 2) -> float:
    model.eval()
    x = torch.rand(batch, 1, size, size)
    times = []
    for i in range(steps + 1):
        start = time.perf_counter()
        model(x)
        if i > 0:
            times.append(time.perf_counter() - start)
    return float(np.median(times))


def self_check(check_pretrained: bool) -> bool:
    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    torch.manual_seed(0)
    spec = model_spec()
    model = build_from_spec(spec)
    model.eval()
    x = torch.rand(2, 1, 240, 240)
    with torch.no_grad():
        y1, y2 = model(x), model(x)
        small = model(torch.rand(1, 1, 160, 160))
    check("forward on 2x1x240x240 gives 2x1x240x240", tuple(y1.shape) == (2, 1, 240, 240), str(tuple(y1.shape)))
    check("forward on 1x1x160x160 gives 1x1x160x160", tuple(small.shape) == (1, 1, 160, 160))
    check("output is finite", bool(torch.isfinite(y1).all()))
    check("eval mode is deterministic", torch.equal(y1, y2))
    check("input normalisation is stored in the weights file",
          "input_mean" in model.state_dict() and "input_std" in model.state_dict())

    rebuilt = build_from_spec(spec)
    rebuilt.load_state_dict(model.state_dict())
    rebuilt.eval()
    with torch.no_grad():
        check("a model rebuilt from the spec + state dict gives identical output", torch.equal(rebuilt(x), y1))

    set_phase(model, "frozen")
    trainable, total = count_parameters(model)
    encoder_total = sum(p.numel() for p in encoder_parameters(model))
    check("frozen phase trains only decoder + head", trainable == total - encoder_total,
          f"{trainable:,} of {total:,}")
    train_mode(model)
    check("frozen encoder BatchNorm stays in eval mode",
          all(not m.training for m in model.net.encoder.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)))
    set_phase(model, "finetune")
    trainable, total = count_parameters(model)
    check("fine-tune phase trains everything", trainable == total, f"{trainable:,}")

    if check_pretrained:
        try:
            pretrained, random_init = build_model(pretrained=True), build_model(pretrained=False)
            w_pre = next(pretrained.net.encoder.parameters())
            w_rnd = next(random_init.net.encoder.parameters())
            ok = (tuple(w_pre.shape) == tuple(w_rnd.shape) and bool(torch.isfinite(w_pre).all())
                  and not torch.equal(w_pre, w_rnd))
            check("ImageNet encoder weights downloaded and loaded", ok, f"first conv {tuple(w_pre.shape)}")
        except Exception as exc:  # noqa: BLE001
            check("ImageNet encoder weights downloaded and loaded", False, f"{type(exc).__name__}: {exc}")

    print(f"\n{sum(results)} of {len(results)} checks passed.")
    return all(results)


def benchmark() -> None:
    import pandas as pd

    from src.segmentation import unet                   # the current model, as the reference

    print("\n=== Speed benchmark (random weights; training step = batch 8 at 160x160; validation = batch 16 at 240x240) ===")
    candidates = [("current U-Net (reference)", lambda: unet.build_model(pretrained=False)),
                  ("U-Net++ resnet18, decoder (128,64,32,16)", lambda: build_model("resnet18", (128, 64, 32, 16), False)),
                  ("U-Net++ resnet18, decoder (256,128,64,32)", lambda: build_model("resnet18", (256, 128, 64, 32), False)),
                  ("U-Net++ mobilenet_v2, decoder (128,64,32,16)", lambda: build_model("mobilenet_v2", (128, 64, 32, 16), False)),
                  ("U-Net++ resnet34, decoder (128,64,32,16)", lambda: build_model("resnet34", (128, 64, 32, 16), False))]
    rows = []
    for name, factory in candidates:
        try:
            candidate = factory()
            params = sum(p.numel() for p in candidate.parameters()) / 1e6
            step, evaluate_step = time_train_step(candidate), time_eval_step(candidate)
        except Exception as exc:  # noqa: BLE001
            print(f"{name}: skipped ({type(exc).__name__}: {exc})")
            continue
        train_min, val_min = 466 * step / 60, 30 * evaluate_step / 60
        rows.append({"model": name, "params (M)": round(params, 2), "train step (s)": round(step, 2),
                     "validation pass (s)": round(evaluate_step, 2), "est. train epoch (min)": round(train_min, 1),
                     "est. validation (min)": round(val_min, 1), "est. epoch total (min)": round(train_min + val_min, 1)})
        print(f"  done: {name}")
    print("\n" + pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="U-Net++ self-check and benchmark")
    parser.add_argument("--check-pretrained", action="store_true", help="also download/load the ImageNet encoder")
    parser.add_argument("--benchmark", action="store_true", help="speed comparison with the current U-Net")
    cli = parser.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))
    print(f"segmentation_models_pytorch {smp.__version__}, torch {torch.__version__}, "
          f"{torch.get_num_threads()} threads\n")
    ok = self_check(cli.check_pretrained)
    if ok and cli.benchmark:
        benchmark()
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()