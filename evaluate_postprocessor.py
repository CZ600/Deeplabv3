#!/usr/bin/env python3
"""
后处理模型评估脚本
使用训练好的权重进行预测并计算精度指标
"""
import os
import argparse
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from PIL import Image
from tqdm import tqdm
from nets.deeplabv3_plus import DeepLab
from nets.deeplab_dino_postprocessor import DeepLabWithDinoPostProcessor
from utils.utils_metrics import fast_hist, per_class_iu, f_score, precision_recall
from utils.utils import cvtColor, preprocess_input, resize_image
import cv2


def load_split_ids_deepglobe(root_path, split_name):
    """
    DeepGlobe 数据集专用：从 txt 文件加载数据集划分
    """
    txt_path = os.path.join(root_path, f"{split_name}.txt")
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"Annotation file not found: {txt_path}")

    ids = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                mask_path = parts[1]
                mask_name = os.path.basename(mask_path)
                mask_id = os.path.splitext(mask_name)[0]
                ids.append(mask_id)

    ids.sort()
    print(f"Loaded {len(ids)} samples from {split_name}.txt")
    return ids


def ensure_label_map(mask):
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = mask.astype(np.uint8)
    # 将 255 转换为 1
    mask[mask == 255] = 1
    return mask


def parse_args():
    parser = argparse.ArgumentParser(description="Postprocessor Evaluation Script")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="/root/autodl-fs/Deepglobe/deepglobe",
        help="Path to DeepGlobe dataset",
    )
    parser.add_argument(
        "--weights-path",
        type=str,
        default="/root/autodl-tmp/Deeplabv3/checkpoint/last_epoch_weights.pth",
        help="Path to trained postprocessor weights",
    )
    parser.add_argument(
        "--deeplab-weights",
        type=str,
        default="/root/autodl-tmp/Deeplabv3/DeeplabPath/DeeplabV3_80batch_deepglobe.pth",
        help="Path to pre-trained DeepLab weights",
    )
    parser.add_argument(
        "--input-shape",
        type=int,
        nargs=2,
        default=[512, 512],
        help="Input image shape (height, width)",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        help="Backbone network",
    )
    parser.add_argument(
        "--downsample-factor",
        type=int,
        default=16,
        help="Downsample factor",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=2,
        help="Number of classes",
    )
    parser.add_argument(
        "--post-iterations",
        type=int,
        default=3,
        help="Postprocessor iterations",
    )
    parser.add_argument(
        "--post-hidden-channels",
        type=int,
        default=32,
        help="Postprocessor hidden channels",
    )
    parser.add_argument(
        "--disable-direction-bridge",
        action="store_true",
        default=True,
        help="Disable direction bridge",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        help="Dataset split to evaluate (val/test)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./eval_output",
        help="Directory to save results",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载数据集划分
    image_ids = load_split_ids_deepglobe(args.dataset_path, args.split)
    gt_dir = os.path.join(args.dataset_path, args.split, "seg")
    data_dir = os.path.join(args.dataset_path, args.split, "data")

    # 构建模型
    print("Building model...")
    deeplab = DeepLab(
        num_classes=args.num_classes,
        backbone=args.backbone,
        downsample_factor=args.downsample_factor,
        pretrained=False,
    )
    
    model = DeepLabWithDinoPostProcessor(
        deeplab,
        num_classes=args.num_classes,
        enable_postprocessor=True,
        postprocessor_loss_weight=0.3,
        num_iterations=args.post_iterations,
        hidden_channels=args.post_hidden_channels,
        num_heads=4,
        use_morphology=True,
        soft_threshold_temperature=0.1,
        morphology_blend_strength=0.35,
        use_direction_bridge=not args.disable_direction_bridge,
        bridge_kernel_size=9,
        bridge_strength=0.35,
        use_context_features=True,
        context_channels_per_source=8,
    )

    # 直接加载完整的后处理权重（已经包含 DeepLab 和后处理模块）
    print(f"Loading full model weights from {args.weights_path}...")
    full_state_dict = torch.load(args.weights_path, map_location=device)
    
    # 检查是否需要移除 module. 前缀
    first_key = next(iter(full_state_dict.keys()))
    if first_key.startswith('module.') and not hasattr(model, 'module'):
        print("Removing 'module.' prefix from weights...")
        new_state_dict = {}
        for k, v in full_state_dict.items():
            new_state_dict[k[7:]] = v
        full_state_dict = new_state_dict
    
    model.load_state_dict(full_state_dict, strict=True)
    
    model = model.to(device)
    model.eval()
    
    if torch.cuda.is_available():
        cudnn.benchmark = True

    # 开始评估
    print("Starting evaluation...")
    hist = np.zeros((args.num_classes, args.num_classes), dtype=np.float64)

    for image_id in tqdm(image_ids):
        image_name = image_id.replace("_mask", "_sat")
        if image_name == image_id:
            image_name = image_id.split("_")[0] + "_sat"
        
        image_path = os.path.join(data_dir, image_name + ".jpg")
        gt_path = os.path.join(gt_dir, image_id + ".png")
        
        # 读取图像
        image = Image.open(image_path)
        label = ensure_label_map(np.array(Image.open(gt_path)))
        
        # 预处理
        original_h, original_w = np.array(image).shape[:2]
        image_data, nw, nh = resize_image(cvtColor(image), (args.input_shape[1], args.input_shape[0]))
        image_data = np.expand_dims(
            np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)),
            0,
        )
        
        # 预测
        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if torch.cuda.is_available():
                images = images.cuda()
            
            pr = model(images)  # shape: [1, 2, H, W]
            pr = torch.nn.functional.softmax(pr[0], dim=0).permute(1, 2, 0).cpu().numpy()
            top = int((args.input_shape[0] - nh) // 2)
            left = int((args.input_shape[1] - nw) // 2)
            pr = pr[top : top + nh, left : left + nw]
            pr = pr.argmax(axis=-1).astype(np.uint8)
            pr = cv2.resize(pr, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
        
        # 计算指标
        hist += fast_hist(label.flatten(), pr.flatten(), args.num_classes)

    # 计算最终指标
    ious = per_class_iu(hist)
    miou = float(np.nanmean(ious) * 100.0)
    
    # 从混淆矩阵计算 precision, recall, f1
    tp = np.diag(hist)
    fp = hist.sum(axis=0) - tp
    fn = hist.sum(axis=1) - tp
    
    epsilon = 1e-10
    precision = np.mean(tp / (tp + fp + epsilon))
    recall = np.mean(tp / (tp + fn + epsilon))
    f1 = 2 * precision * recall / (precision + recall + epsilon)

    # 打印结果
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"mIoU:           {miou:.4f}%")
    print(f"Road IoU:       {ious[1] * 100:.4f}%")
    print(f"Background IoU: {ious[0] * 100:.4f}%")
    print(f"F1 Score:       {f1:.4f}")
    print(f"Precision:      {precision:.4f}")
    print(f"Recall:         {recall:.4f}")
    print("=" * 60)

    # 保存结果
    result_file = os.path.join(args.output_dir, "evaluation_results.txt")
    with open(result_file, "w", encoding="utf-8") as f:
        f.write("Postprocessor Evaluation Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Weights: {args.weights_path}\n")
        f.write(f"Dataset: {args.dataset_path}\n")
        f.write(f"Split: {args.split}\n\n")
        f.write(f"mIoU:           {miou:.4f}%\n")
        f.write(f"Road IoU:       {ious[1] * 100:.4f}%\n")
        f.write(f"Background IoU: {ious[0] * 100:.4f}%\n")
        f.write(f"F1 Score:       {f1:.4f}\n")
        f.write(f"Precision:      {precision:.4f}\n")
        f.write(f"Recall:         {recall:.4f}\n")
    
    print(f"\nResults saved to: {result_file}")


if __name__ == "__main__":
    main()
