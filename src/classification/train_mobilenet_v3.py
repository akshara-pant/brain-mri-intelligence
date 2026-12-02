"""MobileNetV3-Large (ImageNet-pretrained) on BRISC 2025, 4 classes.

    python -m src.classification.train_mobilenet_v3 --check
    python -m src.classification.train_mobilenet_v3
"""
from src.classification import common

CONFIG = {"model": "mobilenet_v3_large", "title": "MobileNetV3-Large (ImageNet-pretrained)", "epochs": 10, "batch_size": 32,
          "lr_backbone": 3e-4, "lr_head": 1e-3, "weight_decay": 1e-2}

if __name__ == "__main__":
    common.main(CONFIG)