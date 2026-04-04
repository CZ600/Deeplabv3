#!/usr/bin/env python3
"""
DeepLabV3+ with DINO PostProcessor - Predict + Val on DeepGlobe dataset.
Uses the same metrics as val_deeplabv3.py: Precision, Accuracy, mIoU, Recall, F1, Connectivity.
"""

import os
import sys
import time
import argparse
import logging

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from nets.deeplabv3_plus import DeepLab
from nets.deeplab_dino_postprocessor import DeepLabWithDinoPostProcessor
from utils.utils import preprocess_input, resize_image


# --------------- model loading ---------------

def load_checkpoint_state_dict(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict):
        for k in ("model_state_dict", "state_dict"):
            if k in checkpoint:
                checkpoint = checkpoint[k]
                break
    clean = {}
    for key, value in checkpoint.items():
        clean[key[7:] if key.startswith("module.") else key] = value
    return clean


def build_model(model_path, device, num_classes=2, backbone="resnet50",
                downsample_factor=16, input_shape=(512, 512),
                post_iterations=3, post_hidden_channels=32,
                use_morphology=True, use_direction_bridge=False,
                use_context_features=True):
    base_model = DeepLab(
        num_classes=num_classes,
        backbone=backbone,
        downsample_factor=downsample_factor,
        pretrained=False,
    )
    model = DeepLabWithDinoPostProcessor(
        base_model,
        num_classes=num_classes,
        enable_postprocessor=True,
        postprocessor_loss_weight=0.3,
        num_iterations=post_iterations,
        hidden_channels=post_hidden_channels,
        num_heads=4,
        use_morphology=use_morphology,
        soft_threshold_temperature=0.1,
        morphology_blend_strength=0.35,
        use_direction_bridge=use_direction_bridge,
        bridge_kernel_size=9,
        bridge_strength=0.35,
        use_context_features=use_context_features,
    )
    state_dict = load_checkpoint_state_dict(model_path, device)
    matched = {}
    model_dict = model.state_dict()
    for key, value in state_dict.items():
        candidates = [key]
        if not key.startswith("deeplab."):
            candidates.append(f"deeplab.{key}")
        for ck in candidates:
            if ck in model_dict and np.shape(model_dict[ck]) == np.shape(value):
                matched[ck] = value
                break
    model_dict.update(matched)
    model.load_state_dict(model_dict, strict=False)
    print(f"Loaded {len(matched)} tensors from {model_path}")
    missing = set(model_dict.keys()) - set(matched.keys())
    if missing:
        print(f"WARNING: {len(missing)} keys not loaded: {list(missing)[:5]}...")
    model.to(device)
    model.eval()
    return model


# --------------- prediction ---------------

def predict_single(model, image_path, input_shape, device):
    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size
    image_resized, nw, nh = resize_image(image, (input_shape[1], input_shape[0]))
    image_np = np.array(image_resized, dtype=np.float32)
    image_np = preprocess_input(image_np)
    image_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1)
        road_prob = probs[0, 1].cpu().numpy()

    top = (input_shape[0] - nh) // 2
    left = (input_shape[1] - nw) // 2
    road_prob = road_prob[top:top + nh, left:left + nw]
    prob_float = cv2.resize(road_prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    prob_uint8 = np.clip(prob_float * 255.0, 0, 255).astype(np.uint8)
    binary_map = (prob_uint8 > 128).astype(np.uint8) * 255
    return prob_uint8, binary_map


def run_prediction(model, data_dir, output_dir, input_shape, device):
    pred_dir = os.path.join(output_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    image_files = sorted([f for f in os.listdir(data_dir) if f.endswith("_sat.jpg")])
    print(f"Found {len(image_files)} test images in {data_dir}")

    for image_file in tqdm(image_files, desc="Predicting"):
        image_path = os.path.join(data_dir, image_file)
        base_name = image_file.replace("_sat.jpg", "")
        prob_map, binary_map = predict_single(model, image_path, input_shape, device)
        cv2.imwrite(os.path.join(pred_dir, f"{base_name}_prob.png"), prob_map)
        cv2.imwrite(os.path.join(pred_dir, f"{base_name}_pred.png"), binary_map)

    print(f"Predictions saved to {pred_dir}")
    return pred_dir


# --------------- metrics (same as val_deeplabv3.py) ---------------

def optimized_thin(binary_img):
    try:
        return cv2.ximgproc.thinning(
            binary_img.astype(np.uint8),
            thinningType=cv2.ximgproc.THINNING_ZHANGSUEN,
        )
    except AttributeError:
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        thinned = binary_img.copy()
        for _ in range(5):
            thinned = cv2.erode(thinned, kernel)
        return thinned


def fast_thin_image(image_path):
    im = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")
    _, binary = cv2.threshold(im, 128, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    return optimized_thin(dilated)


def calculate_connectivity(pred_dir, mask_dir, log_path=None):
    ratio_list = []
    pred_files = [f for f in os.listdir(pred_dir) if f.endswith("_pred.png")]

    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        log_f = open(log_path, "w")
    else:
        log_f = None

    for pred_file in pred_files:
        base_name = pred_file[:-9]
        mask_path = os.path.join(mask_dir, f"{base_name}_mask.png")
        pred_path = os.path.join(pred_dir, pred_file)
        if not os.path.exists(mask_path):
            continue
        try:
            pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            if pred is None:
                continue
            pred_bin = cv2.threshold(pred, 128, 255, cv2.THRESH_BINARY)[1]
            thinned_gt = fast_thin_image(mask_path)
            if pred_bin.shape != thinned_gt.shape:
                pred_bin = cv2.resize(pred_bin, (thinned_gt.shape[1], thinned_gt.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)
            valid_gt = np.count_nonzero(thinned_gt)
            if valid_gt == 0:
                continue
            ratio = np.count_nonzero(cv2.bitwise_and(thinned_gt, pred_bin)) / valid_gt
            ratio_list.append(ratio)
            if log_f:
                log_f.write(f"{base_name}: {ratio:.4f}\n")
        except Exception as e:
            print(f"Error {pred_file}: {e}")
            continue

    if log_f:
        log_f.close()

    avg = float(np.mean(ratio_list)) if ratio_list else 0.0
    return avg


def calculate_basic_metrics(pred_dir, mask_dir):
    tp = fp = fn = tn = 0
    pred_files = [f for f in os.listdir(pred_dir) if f.endswith("_pred.png")]
    print(f"Computing metrics over {len(pred_files)} predictions")

    for filename in pred_files:
        base_name = filename[:-9]
        mask_path = os.path.join(mask_dir, f"{base_name}_mask.png")
        if not os.path.exists(mask_path):
            continue
        mask = np.array(Image.open(mask_path))
        pred = np.array(Image.open(os.path.join(pred_dir, filename)))
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]
        if len(pred.shape) == 3:
            pred = pred[:, :, 0]
        if pred.shape != mask.shape:
            pred = cv2.resize(pred, (mask.shape[1], mask.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        mask_bin = mask > 128
        pred_bin = pred > 128
        tp += np.sum(pred_bin & mask_bin)
        fp += np.sum(pred_bin & ~mask_bin)
        fn += np.sum(~pred_bin & mask_bin)
        tn += np.sum(~pred_bin & ~mask_bin)

    eps = 1e-10
    iou_road = tp / (tp + fp + fn + eps)
    iou_bg = tn / (tn + fp + fn + eps)
    miou = (iou_road + iou_bg) / 2
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    return miou, accuracy, precision, recall, f1, iou_road, iou_bg


def evaluate(pred_dir, mask_dir, output_dir):
    print("=" * 50)
    print("Evaluating predictions...")
    print(f"  Pred dir:  {pred_dir}")
    print(f"  Mask dir:  {mask_dir}")
    print("=" * 50)

    miou, accuracy, precision, recall, f1, road_iou, bg_iou = calculate_basic_metrics(pred_dir, mask_dir)
    print(f"Confusion matrix stats: TP={precision:.0f}x FP={recall:.0f}x")

    conn_log = os.path.join(output_dir, "connectivity.log")
    connectivity = calculate_connectivity(pred_dir, mask_dir, log_path=conn_log)

    results = {
        "precision": precision,
        "accuracy": accuracy,
        "recall": recall,
        "f1_score": f1,
        "miou": miou,
        "road_iou": road_iou,
        "background_iou": bg_iou,
        "connectivity": connectivity,
    }

    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"  Precision:       {precision:.4f}")
    print(f"  Accuracy:        {accuracy:.4f}")
    print(f"  Recall:          {recall:.4f}")
    print(f"  F1 Score:        {f1:.4f}")
    print(f"  mIoU:            {miou:.4f}")
    print(f"  Road IoU:        {road_iou:.4f}")
    print(f"  Background IoU:  {bg_iou:.4f}")
    print(f"  Connectivity:    {connectivity:.4f}")
    print("=" * 50)

    result_file = os.path.join(output_dir, "evaluation_metrics.txt")
    with open(result_file, "w", encoding="utf-8") as f:
        f.write("DeepLabV3+ PostProcessor Evaluation\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        for k, v in results.items():
            f.write(f"  {k:20s}: {v:.4f}\n")
    print(f"Results saved to {result_file}")

    return results


# --------------- main ---------------

def main():
    parser = argparse.ArgumentParser(description="Predict + Val on DeepGlobe")
    parser.add_argument("--model_path", type=str,
                        default="/root/autodl-tmp/Deeplabv3/checkpoint/best_epoch_weights.pth",
                        help="Path to trained model checkpoint")
    parser.add_argument("--dataset_path", type=str,
                        default="/root/autodl-fs/Deepglobe/deepglobe",
                        help="DeepGlobe dataset root (must contain test/data, test/seg)")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"],
                        help="Which split to evaluate")
    parser.add_argument("--output_dir", type=str,
                        default="/root/autodl-tmp/Deeplabv3/output_prediction",
                        help="Output directory for predictions and results")
    parser.add_argument("--backbone", type=str, default="resnet50")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--downsample_factor", type=int, default=16)
    parser.add_argument("--input_shape", type=int, nargs=2, default=[512, 512])
    parser.add_argument("--post_iterations", type=int, default=3)
    parser.add_argument("--post_hidden_channels", type=int, default=32)
    parser.add_argument("--use_morphology", action="store_true", default=True)
    parser.add_argument("--no_morphology", action="store_true", default=False)
    parser.add_argument("--use_direction_bridge", action="store_true", default=False)
    parser.add_argument("--no_context_features", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    use_morphology = args.use_morphology and not args.no_morphology
    use_direction_bridge = args.use_direction_bridge
    use_context_features = not args.no_context_features

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    print(f"Device: {device}")

    data_dir = os.path.join(args.dataset_path, args.split, "data")
    mask_dir = os.path.join(args.dataset_path, args.split, "seg")
    assert os.path.isdir(data_dir), f"Data dir not found: {data_dir}"
    assert os.path.isdir(mask_dir), f"Mask dir not found: {mask_dir}"

    model = build_model(
        args.model_path, device,
        num_classes=args.num_classes,
        backbone=args.backbone,
        downsample_factor=args.downsample_factor,
        input_shape=tuple(args.input_shape),
        post_iterations=args.post_iterations,
        post_hidden_channels=args.post_hidden_channels,
        use_morphology=use_morphology,
        use_direction_bridge=use_direction_bridge,
        use_context_features=use_context_features,
    )

    t0 = time.time()
    pred_dir = run_prediction(model, data_dir, args.output_dir,
                              tuple(args.input_shape), device)
    results = evaluate(pred_dir, mask_dir, args.output_dir)
    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
