#!/usr/bin/env python3
"""
Step 1: Train DeepLabV3+ (ResNet50) base model on DeepGlobe.
This produces the deeplab weights needed for postprocessor training.
"""

import sys
from train_deepglobe import main as train_main


if __name__ == "__main__":
    default_args = [
        "train_deepglobe.py",
        "--dataset-path",
        "/root/autodl-fs/Deepglobe/deepglobe",
        "--logs-dir",
        "/root/tf-logs/logs_deeplab_resnet50",
        "--save-dir",
        "/root/autodl-tmp/Deeplabv3/checkpoint_deeplab_resnet50",
        "--epochs",
        "80",
        "--batch-size",
        "6",
        "--num-workers",
        "8",
        "--input-shape",
        "512",
        "512",
        "--backbone",
        "resnet50",
        "--downsample-factor",
        "16",
        "--lr",
        "0.007",
        "--min-lr",
        "0.00001",
        "--optimizer",
        "sgd",
        "--focal-loss",
        "--dice-loss",
        "--cls-weights",
        "--save-period",
        "5",
        "--eval-period",
        "1",
        "--num-classes",
        "2",
    ]
    sys.argv = default_args
    train_main()
