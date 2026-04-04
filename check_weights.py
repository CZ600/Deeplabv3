#!/usr/bin/env python3
import torch

weights_path = "/root/autodl-tmp/Deeplabv3/checkpoint/best_epoch_weights.pth"
state_dict = torch.load(weights_path, map_location="cpu")

print("Weights keys:")
for i, key in enumerate(state_dict.keys()):
    if i < 50:
        print(f"  {key}")
    elif i == 50:
        print(f"  ... and {len(state_dict) - 50} more keys")

print(f"\nTotal keys: {len(state_dict)}")
