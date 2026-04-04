#!/usr/bin/env python3
"""
快速检查 - 看看标签值是什么
"""
import os
import numpy as np
from PIL import Image

dataset_path = "/root/autodl-fs/Deepglobe/deepglobe"
gt_dir = os.path.join(dataset_path, "val", "seg")

# 读取前几个标签
for filename in os.listdir(gt_dir)[:5]:
    if filename.endswith(".png"):
        path = os.path.join(gt_dir, filename)
        img = np.array(Image.open(path))
        print(f"{filename}: shape={img.shape}, unique values={np.unique(img)}")
        if img.ndim == 3:
            print(f"  Channel 0 unique: {np.unique(img[:, :, 0])}")
