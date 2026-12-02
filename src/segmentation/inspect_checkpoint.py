"""Read-only inspection of the pretrained BraTS U-Net checkpoint. Changes nothing.

    python src\\segmentation\\inspect_checkpoint.py

Prints every parameter name, shape and dtype, checks for BatchNorm buffers and convolution biases, counts
parameters, and writes the same listing to outputs/segmentation/checkpoint_keys.txt.
"""
from __future__ import annotations

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "segmentation" / "pretrained_unet" / "brats_unet_modell.pth"
OUT_FILE = ROOT / "outputs" / "segmentation" / "checkpoint_keys.txt"


def main() -> None:
    if not CHECKPOINT.exists():
        raise SystemExit(f"Checkpoint not found: {CHECKPOINT}")
    obj = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    print(f"Top-level type: {type(obj).__name__}")
    if isinstance(obj, dict) and "state_dict" in obj:
        print("Wrapped checkpoint; keys:", list(obj.keys()))
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        raise SystemExit("Not a state dict; paste this message to Claude.")

    lines, total, trainable_like = [], 0, 0
    for name, tensor in obj.items():
        if not torch.is_tensor(tensor):
            lines.append(f"{name}: NOT A TENSOR ({type(tensor).__name__})")
            continue
        lines.append(f"{name:<45} {str(tuple(tensor.shape)):<20} {str(tensor.dtype).replace('torch.', '')}")
        total += tensor.numel()
        if not name.endswith(("running_mean", "running_var", "num_batches_tracked")):
            trainable_like += tensor.numel()

    names = list(obj.keys())
    summary = [
        f"Entries: {len(names)}",
        f"Total elements: {total:,}   (excluding BatchNorm buffers: {trainable_like:,})",
        f"'module.' prefix present: {any(n.startswith('module.') for n in names)}",
        f"BatchNorm running_mean present: {any(n.endswith('running_mean') for n in names)}",
        f"num_batches_tracked present: {any(n.endswith('num_batches_tracked') for n in names)}",
        f"Convolution biases present (names ending conv.N.bias): "
        f"{any('conv' in n and n.endswith('.bias') and 'final' not in n and 'up' not in n.split('.')[0] for n in names)}",
        f"Top-level modules: {sorted({n.split('.')[0] for n in names})}",
    ]
    text = "\n".join(summary + [""] + lines)
    print(text)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(text, encoding="utf-8")
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()