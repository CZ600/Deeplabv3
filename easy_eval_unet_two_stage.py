#!/usr/bin/env python3
"""
UNet(ResNet50)+DinoPostProcessor 预测与评估脚本
使用训练好的权重对 val/test 集进行预测，计算 mIoU/F1/Precision/Recall，并保存预测图。
"""

import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import cv2
from PIL import Image
from tqdm import tqdm

from nets.unet import UNet
from nets.unet_dino_postprocessor import UNetWithDinoPostProcessor
from utils.utils_metrics import fast_hist, per_class_iu
from utils.utils import cvtColor, preprocess_input, resize_image


def load_split_ids_deepglobe(root_path, split_name):
    txt_path = os.path.join(root_path, f"{split_name}.txt")
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"Annotation file not found: {txt_path}")
    ids = []
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                mask_name = os.path.basename(parts[1])
                ids.append(os.path.splitext(mask_name)[0])
    ids.sort()
    print(f"Loaded {len(ids)} samples from {split_name}.txt")
    return ids


def ensure_label_map(mask):
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = mask.astype(np.uint8)
    mask[mask == 255] = 1
    return mask


def optimized_thin(binary_img):
    try:
        thinned = cv2.ximgproc.thinning(
            binary_img.astype(np.uint8),
            thinningType=cv2.ximgproc.THINNING_ZHANGSUEN,
        )
        return thinned
    except AttributeError:
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        thinned = binary_img.copy()
        for _ in range(5):
            thinned = cv2.erode(thinned, kernel)
        return thinned


def thin_mask(mask_path):
    im = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    _, binary = cv2.threshold(im, 128, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    return optimized_thin(dilated)


def compute_connectivity(pred_dir, gt_dir, image_ids):
    print("\nComputing connectivity...")
    ratio_list = []
    for image_id in tqdm(image_ids, desc="Connectivity"):
        pred_path = os.path.join(pred_dir, f"{image_id}_pred.png")
        gt_path = os.path.join(gt_dir, f"{image_id}.png")
        if not os.path.exists(pred_path) or not os.path.exists(gt_path):
            continue

        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        if pred is None:
            continue
        _, pred_bin = cv2.threshold(pred, 128, 255, cv2.THRESH_BINARY)

        thinned_gt = thin_mask(gt_path)
        if thinned_gt is None:
            continue
        valid_gt = np.count_nonzero(thinned_gt)
        if valid_gt == 0:
            continue

        matched = cv2.bitwise_and(thinned_gt, pred_bin)
        ratio_list.append(np.count_nonzero(matched) / valid_gt)

    avg = np.mean(ratio_list) if ratio_list else 0.0
    print(f"Connectivity: {avg:.4f} ({len(ratio_list)} valid pairs)")
    return avg


def build_model(num_classes, base_c, bilinear, device):
    base_model = UNet(
        num_classes=num_classes, base_c=base_c, bilinear=bilinear, pretrained=False
    )
    model = UNetWithDinoPostProcessor(
        base_model,
        num_classes=num_classes,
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
    )
    model = model.to(device)
    return model


def load_weights(model, weights_path, device):
    state_dict = torch.load(weights_path, map_location=device)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    clean = {}
    for k, v in state_dict.items():
        clean[k[7:] if k.startswith("module.") else k] = v
    model.load_state_dict(clean, strict=True)
    print(f"Loaded weights from {weights_path} ({len(clean)} tensors)")


if __name__ == "__main__":
    weights_path = r"./checkpoints_unet_two_stage/ep100-loss0.278-val_loss0.279.pth"
    dataset_path = r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe"
    output_dir = "./output_unet_two_stage"
    split = "val"
    input_shape = [512, 512]
    num_classes = 2
    base_c = 64
    bilinear = True
    save_predict_images = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    image_ids = load_split_ids_deepglobe(dataset_path, split)
    gt_dir = os.path.join(dataset_path, split, "seg")
    data_dir = os.path.join(dataset_path, split, "data")

    if save_predict_images:
        pred_dir = os.path.join(output_dir, "predict")
        os.makedirs(pred_dir, exist_ok=True)

    model = build_model(num_classes, base_c, bilinear, device)
    load_weights(model, weights_path, device)
    model.eval()

    if device.type == "cuda":
        cudnn.benchmark = True

    print(f"\nEvaluating {len(image_ids)} images on '{split}' split...")
    hist = np.zeros((num_classes, num_classes), dtype=np.float64)

    for image_id in tqdm(image_ids, desc="Evaluating"):
        image_name = image_id.replace("_mask", "_sat")
        if image_name == image_id:
            image_name = image_id.split("_")[0] + "_sat"

        image_path = os.path.join(data_dir, image_name + ".jpg")
        gt_path = os.path.join(gt_dir, image_id + ".png")

        image = Image.open(image_path)
        label = ensure_label_map(np.array(Image.open(gt_path)))

        original_h, original_w = np.array(image).shape[:2]
        image_data, nw, nh = resize_image(
            cvtColor(image), (input_shape[1], input_shape[0])
        )
        image_data = np.expand_dims(
            np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)),
            0,
        )

        with torch.no_grad():
            images_tensor = torch.from_numpy(image_data)
            if device.type == "cuda":
                images_tensor = images_tensor.cuda()

            pr = model(images_tensor)
            pr = F.softmax(pr[0], dim=0).permute(1, 2, 0).cpu().numpy()
            top = int((input_shape[0] - nh) // 2)
            left = int((input_shape[1] - nw) // 2)
            pr = pr[top : top + nh, left : left + nw]
            pr = pr.argmax(axis=-1).astype(np.uint8)
            pr = cv2.resize(
                pr, (original_w, original_h), interpolation=cv2.INTER_NEAREST
            )

        hist += fast_hist(label.flatten(), pr.flatten(), num_classes)

        if save_predict_images:
            save_img = (pr * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(pred_dir, f"{image_id}_pred.png"), save_img)

    ious = per_class_iu(hist)
    miou = float(np.nanmean(ious) * 100.0)

    tp = np.diag(hist)
    fp = hist.sum(axis=0) - tp
    fn = hist.sum(axis=1) - tp
    eps = 1e-10
    precision = np.mean(tp / (tp + fp + eps))
    recall = np.mean(tp / (tp + fn + eps))
    f1 = 2 * precision * recall / (precision + recall + eps)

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

    connectivity = 0.0
    if save_predict_images:
        connectivity = compute_connectivity(pred_dir, gt_dir, image_ids)

    print("\n" + "=" * 60)
    print("Final Evaluation Results")
    print("=" * 60)
    print(f"mIoU:           {miou:.4f}%")
    print(f"Road IoU:       {ious[1] * 100:.4f}%")
    print(f"Background IoU: {ious[0] * 100:.4f}%")
    print(f"F1 Score:       {f1:.4f}")
    print(f"Precision:      {precision:.4f}")
    print(f"Recall:         {recall:.4f}")
    print(f"Connectivity:   {connectivity:.4f}")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)
    result_file = os.path.join(output_dir, "evaluation_results.txt")
    with open(result_file, "w", encoding="utf-8") as f:
        f.write("UNet(ResNet50)+DinoPost Evaluation Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Weights: {weights_path}\n")
        f.write(f"Dataset: {dataset_path}\n")
        f.write(f"Split:   {split}\n\n")
        f.write(f"mIoU:           {miou:.4f}%\n")
        f.write(f"Road IoU:       {ious[1] * 100:.4f}%\n")
        f.write(f"Background IoU: {ious[0] * 100:.4f}%\n")
        f.write(f"F1 Score:       {f1:.4f}\n")
        f.write(f"Precision:      {precision:.4f}\n")
        f.write(f"Recall:         {recall:.4f}\n")
        f.write(f"Connectivity:   {connectivity:.4f}\n")
    print(f"\nResults saved to: {result_file}")
