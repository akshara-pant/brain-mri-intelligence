"""EfficientNet-B0 (ImageNet-pretrained) on BRISC 2025, 4 classes.

    python -m src.classification.train_efficientnet_b0 --check
    python -m src.classification.train_efficientnet_b0
"""
from src.classification import common

CONFIG = {"model": "efficientnet_b0", "title": "EfficientNet-B0 (ImageNet-pretrained)", "epochs": 10, "batch_size": 32,
          "lr_backbone": 3e-4, "lr_head": 1e-3, "weight_decay": 1e-2}

if __name__ == "__main__":
    common.main(CONFIG)