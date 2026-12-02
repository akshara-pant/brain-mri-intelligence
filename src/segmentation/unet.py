"""2D U-Net matching the pretrained BraTS checkpoint (brats_unet_modell.pth).

The architecture is INFERRED from the checkpoint's parameter names and shapes, not taken from the original code:
  - every block: Conv3x3(no bias) -> BatchNorm -> ReLU, twice
  - encoder: down1 (1->32), down2 (32->64), down3 (64->128), bridge (128->256), MaxPool2d(2) between them
  - decoder: ConvTranspose2d(2x2, stride 2), concatenate with the skip, then a block; final 1x1 conv to 1 channel
  - padding 1 (output has the input size); the model returns LOGITS (apply sigmoid yourself)
Unknown from the weights alone: the concatenation order. Both are supported via `concat_order`.

    python -m src.segmentation.unet        # synthetic self-check, no dataset needed
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
PRETRAINED_PATH = ROOT / "models" / "segmentation" / "pretrained_unet" / "brats_unet_modell.pth"
ENCODER_MODULES = ("down1", "down2", "down3", "bridge")
DECODER_MODULES = ("up3", "up_conv3", "up2", "up_conv2", "up1", "up_conv1", "final_conv")
CONCAT_ORDERS = ("skip_first", "up_first")

# Numbers derived from the checkpoint listing you pasted (parameters only, BatchNorm buffers excluded)
EXPECTED_PARAMETERS = 1_926_433
EXPECTED_STATE_ELEMENTS = 1_929_263
EXPECTED_ENCODER_PARAMETERS = 1_172_640
EXPECTED_DECODER_PARAMETERS = 753_793


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, concat_order: str = "skip_first") -> None:
        super().__init__()
        if concat_order not in CONCAT_ORDERS:
            raise ValueError(f"concat_order must be one of {CONCAT_ORDERS}")
        self.concat_order = concat_order
        self.pool = nn.MaxPool2d(2)
        self.down1 = DoubleConv(1, 32)
        self.down2 = DoubleConv(32, 64)
        self.down3 = DoubleConv(64, 128)
        self.bridge = DoubleConv(128, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.up_conv1 = DoubleConv(64, 32)
        self.final_conv = nn.Conv2d(32, 1, kernel_size=1)

    def _merge(self, up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        pair = (skip, up) if self.concat_order == "skip_first" else (up, skip)
        return torch.cat(pair, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        b = self.bridge(self.pool(d3))
        u3 = self.up_conv3(self._merge(self.up3(b), d3))
        u2 = self.up_conv2(self._merge(self.up2(u3), d2))
        u1 = self.up_conv1(self._merge(self.up1(u2), d1))
        return self.final_conv(u1)


def build_model(pretrained: bool = True, concat_order: str = "skip_first") -> UNet:
    """New U-Net; with pretrained=True the BraTS weights are loaded with strict=True."""
    model = UNet(concat_order)
    if pretrained:
        if not PRETRAINED_PATH.exists():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {PRETRAINED_PATH}")
        state = torch.load(PRETRAINED_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    return model


def set_phase(model: UNet, phase: str) -> None:
    """'frozen': only the decoder trains. 'finetune': the whole network trains."""
    if phase not in ("frozen", "finetune"):
        raise ValueError("phase must be 'frozen' or 'finetune'")
    for param in model.parameters():
        param.requires_grad = True
    if phase == "frozen":
        for name in ENCODER_MODULES:
            for param in getattr(model, name).parameters():
                param.requires_grad = False


def train_mode(model: nn.Module) -> None:
    """Training mode, except BatchNorm layers whose parameters are frozen: they keep their pretrained statistics."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in module.parameters(recurse=False)):
                module.eval()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameters, BatchNorm buffers not included."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- self-check
def main() -> None:
    results: list[bool] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    torch.manual_seed(0)
    model = build_model(pretrained=False)
    model.eval()
    x = torch.rand(2, 1, 240, 240)
    with torch.no_grad():
        y1, y2 = model(x), model(x)
    check("forward pass on 2x1x240x240 gives 2x1x240x240", tuple(y1.shape) == (2, 1, 240, 240), str(tuple(y1.shape)))
    check("output is finite", bool(torch.isfinite(y1).all()))
    check("eval mode is deterministic", torch.equal(y1, y2))

    total = sum(p.numel() for p in model.parameters())
    state_total = sum(t.numel() for t in model.state_dict().values())
    check("parameter count matches the checkpoint", total == EXPECTED_PARAMETERS, f"{total:,} vs {EXPECTED_PARAMETERS:,}")
    check("state-dict element count matches the checkpoint", state_total == EXPECTED_STATE_ELEMENTS,
          f"{state_total:,} vs {EXPECTED_STATE_ELEMENTS:,}")

    if not PRETRAINED_PATH.exists():
        check("pretrained checkpoint exists", False, str(PRETRAINED_PATH))
    else:
        reference = torch.load(PRETRAINED_PATH, map_location="cpu", weights_only=True)
        for order in CONCAT_ORDERS:
            try:
                loaded = build_model(pretrained=True, concat_order=order)
                same = all(torch.equal(reference[k], v) for k, v in loaded.state_dict().items())
                check(f"strict load, concat_order={order}", same, "all tensors identical to the file")
            except Exception as exc:  # noqa: BLE001
                check(f"strict load, concat_order={order}", False, f"{type(exc).__name__}: {exc}")

    set_phase(model, "frozen")
    trainable, _ = count_parameters(model)
    check("frozen phase trains only the decoder", trainable == EXPECTED_DECODER_PARAMETERS,
          f"{trainable:,} vs {EXPECTED_DECODER_PARAMETERS:,}")
    train_mode(model)
    check("frozen encoder BatchNorm stays in eval mode, decoder BatchNorm trains",
          (not model.down1.conv[1].training) and (not model.bridge.conv[4].training)
          and model.up_conv1.conv[1].training)
    set_phase(model, "finetune")
    trainable, total = count_parameters(model)
    check("fine-tune phase trains everything", trainable == total == EXPECTED_PARAMETERS, f"{trainable:,}")
    check("encoder + decoder parameters add up", EXPECTED_ENCODER_PARAMETERS + EXPECTED_DECODER_PARAMETERS == total)

    print(f"\n{sum(results)} of {len(results)} checks passed.")
    print("Note: these checks cannot tell which concatenation order the original model used. "
          "train.py will compare both on real validation images.")
    if not all(results):
        sys.exit(1)


if __name__ == "__main__":
    main()