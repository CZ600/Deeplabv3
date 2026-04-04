#!/usr/bin/env python3
"""
调试脚本 - 检查模型预测和标签
"""
import os
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from PIL import Image
from nets.deeplabv3_plus import DeepLab
from nets.deeplab_dino_postprocessor import DeepLabWithDinoPostProcessor
from utils.utils import cvtColor, preprocess_input, resize_image
import cv2


def main():
    # 设置
    weights_path = "/root/autodl-tmp/Deeplabv3/checkpoint/last_epoch_weights.pth"
    dataset_path = "/root/autodl-fs/Deepglobe/deepglobe"
    split = "val"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载数据集划分
    from evaluate_postprocessor import load_split_ids_deepglobe, ensure_label_map
    image_ids = load_split_ids_deepglobe(dataset_path, split)
    gt_dir = os.path.join(dataset_path, split, "seg")
    data_dir = os.path.join(dataset_path, split, "data")

    # 构建模型
    print("Building model...")
    deeplab = DeepLab(
        num_classes=2,
        backbone="resnet50",
        downsample_factor=16,
        pretrained=False,
    )
    
    model = DeepLabWithDinoPostProcessor(
        deeplab,
        num_classes=2,
        enable_postprocessor=True,
        postprocessor_loss_weight=0.3,
        num_iterations=3,
        hidden_channels=32,
        num_heads=4,
        use_morphology=True,
        soft_threshold_temperature=0.1,
        morphology_blend_strength=0.35,
        use_direction_bridge=False,
        bridge_kernel_size=9,
        bridge_strength=0.35,
        use_context_features=True,
        context_channels_per_source=8,
    )

    # 加载权重
    print(f"Loading weights...")
    full_state_dict = torch.load(weights_path, map_location=device)
    
    first_key = next(iter(full_state_dict.keys()))
    print(f"First weight key: {first_key}")
    
    model.load_state_dict(full_state_dict, strict=True)
    print("Weights loaded successfully!")
    
    model = model.to(device)
    model.eval()
    
    if torch.cuda.is_available():
        cudnn.benchmark = True

    # 测试前几张图
    for idx, image_id in enumerate(image_ids[:3]):
        print(f"\n=== Sample {idx}: {image_id} ===")
        
        image_name = image_id.replace("_mask", "_sat")
        if image_name == image_id:
            image_name = image_id.split("_")[0] + "_sat"
        
        image_path = os.path.join(data_dir, image_name + ".jpg")
        gt_path = os.path.join(gt_dir, image_id + ".png")
        
        # 读取图像
        image = Image.open(image_path)
        label = ensure_label_map(np.array(Image.open(gt_path)))
        
        print(f"Label - road: {np.sum(label == 1)}, bg: {np.sum(label == 0)}")
        
        # 预处理
        original_h, original_w = np.array(image).shape[:2]
        image_data, nw, nh = resize_image(cvtColor(image), (512, 512))
        image_data = np.expand_dims(
            np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)),
            0,
        )
        
        # 预测
        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if torch.cuda.is_available():
                images = images.cuda()
            
            print("Forward pass...")
            outputs = model(images)
            print(f"Model output type: {type(outputs)}")
            if isinstance(outputs, (list, tuple)):
                print(f"Output length: {len(outputs)}")
                pr = outputs[0]
            else:
                pr = outputs
            
            print(f"Logits shape: {pr.shape}")
            print(f"Logits min/max: {pr.min().item():.4f} / {pr.max().item():.4f}")
            
            pr_softmax = torch.nn.functional.softmax(pr, dim=0)
            print(f"After softmax - class 0 mean: {pr_softmax[0].mean().item():.4f}, class 1 mean: {pr_softmax[1].mean().item():.4f}")
            
            pr_np = pr_softmax.permute(1, 2, 0).cpu().numpy()
            top = int((512 - nh) // 2)
            left = int((512 - nw) // 2)
            pr_np = pr_np[top : top + nh, left : left + nw]
            pr_argmax = pr_np.argmax(axis=-1).astype(np.uint8)
            pr_argmax = cv2.resize(pr_argmax, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            
            print(f"Prediction - road: {np.sum(pr_argmax == 1)}, bg: {np.sum(pr_argmax == 0)}")


if __name__ == "__main__":
    main()
