#!/usr/bin/env python3
"""
UNet evaluation script for DeepGlobe road extraction.

Metrics:
- Precision
- Accuracy
- Recall
- F1 Score
- mIoU
- Road IoU
- Background IoU
- Connectivity
"""

import argparse
import os
import time
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image


def optimized_thin(binary_img: np.ndarray) -> np.ndarray:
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


def fast_thin_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")

    _, binary = cv2.threshold(image, 128, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    return optimized_thin(dilated)


def load_binary_mask(image_path: str) -> np.ndarray:
    image = np.array(Image.open(image_path))
    if image.ndim == 3:
        image = image[:, :, 0]
    return (image > 128).astype(np.uint8)


def calculate_basic_metrics(pred_folder: str, mask_folder: str) -> Tuple[float, float, float, float, float]:
    tp_total = fp_total = fn_total = tn_total = 0
    pred_files = sorted(name for name in os.listdir(pred_folder) if name.endswith("_pred.png"))

    print(f"Calculating basic metrics on {len(pred_files)} prediction files.")

    for pred_file in pred_files:
        base_name = pred_file[:-9]
        pred_path = os.path.join(pred_folder, pred_file)
        mask_path = os.path.join(mask_folder, f"{base_name}_mask.png")
        if not os.path.exists(mask_path):
            print(f"Warning: missing mask for {pred_file}")
            continue

        pred_bin = load_binary_mask(pred_path)
        mask_bin = load_binary_mask(mask_path)

        if pred_bin.shape != mask_bin.shape:
            pred_bin = cv2.resize(
                pred_bin,
                (mask_bin.shape[1], mask_bin.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        tp_total += int(np.sum(pred_bin & mask_bin))
        fp_total += int(np.sum(pred_bin & (1 - mask_bin)))
        fn_total += int(np.sum((1 - pred_bin) & mask_bin))
        tn_total += int(np.sum((1 - pred_bin) & (1 - mask_bin)))

    epsilon = 1e-10
    iou_road = tp_total / (tp_total + fp_total + fn_total + epsilon)
    iou_background = tn_total / (tn_total + fp_total + fn_total + epsilon)
    miou = (iou_road + iou_background) / 2.0
    accuracy = (tp_total + tn_total) / (tp_total + tn_total + fp_total + fn_total + epsilon)
    precision = tp_total / (tp_total + fp_total + epsilon)
    recall = tp_total / (tp_total + fn_total + epsilon)
    f1_score = 2.0 * precision * recall / (precision + recall + epsilon)

    print("Confusion matrix totals:")
    print(f"TP: {tp_total}")
    print(f"FP: {fp_total}")
    print(f"FN: {fn_total}")
    print(f"TN: {tn_total}")
    print(f"Total: {tp_total + fp_total + fn_total + tn_total}")

    return miou, accuracy, precision, recall, f1_score


def calculate_iou_per_class(pred_folder: str, mask_folder: str) -> Dict[str, float]:
    road_intersection = 0
    road_union = 0
    background_intersection = 0
    background_union = 0

    pred_files = sorted(name for name in os.listdir(pred_folder) if name.endswith("_pred.png"))
    for pred_file in pred_files:
        base_name = pred_file[:-9]
        pred_path = os.path.join(pred_folder, pred_file)
        mask_path = os.path.join(mask_folder, f"{base_name}_mask.png")
        if not os.path.exists(mask_path):
            continue

        pred_bin = load_binary_mask(pred_path)
        mask_bin = load_binary_mask(mask_path)

        if pred_bin.shape != mask_bin.shape:
            pred_bin = cv2.resize(
                pred_bin,
                (mask_bin.shape[1], mask_bin.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        road_intersection += int(np.sum(pred_bin & mask_bin))
        road_union += int(np.sum(pred_bin | mask_bin))

        background_pred = 1 - pred_bin
        background_mask = 1 - mask_bin
        background_intersection += int(np.sum(background_pred & background_mask))
        background_union += int(np.sum(background_pred | background_mask))

    epsilon = 1e-10
    road_iou = road_intersection / (road_union + epsilon)
    background_iou = background_intersection / (background_union + epsilon)

    return {
        "road": road_iou,
        "background": background_iou,
        "miou": (road_iou + background_iou) / 2.0,
    }


def batch_calculate_connectivity(pred_folder: str, mask_folder: str, log_path: str) -> float:
    start_time = time.time()
    ratios = []
    valid_pairs = 0

    pred_files = sorted(name for name in os.listdir(pred_folder) if name.endswith("_pred.png"))
    with open(log_path, "w", encoding="utf-8") as log_file:
        for pred_file in pred_files:
            base_name = pred_file[:-9]
            pred_path = os.path.join(pred_folder, pred_file)
            mask_path = os.path.join(mask_folder, f"{base_name}_mask.png")
            if not os.path.exists(mask_path):
                continue

            pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
            if pred is None:
                continue
            _, pred_bin = cv2.threshold(pred, 128, 255, cv2.THRESH_BINARY)

            thinned_gt = fast_thin_image(mask_path)
            if pred_bin.shape != thinned_gt.shape:
                pred_bin = cv2.resize(
                    pred_bin,
                    (thinned_gt.shape[1], thinned_gt.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            valid_gt = int(np.count_nonzero(thinned_gt))
            if valid_gt == 0:
                continue

            matched = cv2.bitwise_and(thinned_gt, pred_bin)
            ratio = float(np.count_nonzero(matched) / valid_gt)
            ratios.append(ratio)
            valid_pairs += 1
            log_file.write(f"{base_name}: {ratio:.4f}\n")

        average_ratio = float(np.mean(ratios)) if ratios else 0.0
        log_file.write(
            f"\nProcessing time: {time.time() - start_time:.2f}s\n"
            f"Valid pairs: {valid_pairs}\n"
            f"Average connectivity: {average_ratio:.4f}\n"
        )

    print(f"Connectivity valid pairs: {valid_pairs}")
    print(f"Connectivity: {average_ratio:.4f}")
    return average_ratio


def calculate_all_metrics(pred_folder: str, mask_folder: str, output_dir: str) -> Dict[str, float]:
    print(f"Prediction folder: {pred_folder}")
    print(f"Mask folder: {mask_folder}")
    print("=" * 50)

    miou, accuracy, precision, recall, f1_score = calculate_basic_metrics(pred_folder, mask_folder)
    class_ious = calculate_iou_per_class(pred_folder, mask_folder)
    connectivity = batch_calculate_connectivity(
        pred_folder,
        mask_folder,
        log_path=os.path.join(output_dir, "connectivity.log"),
    )

    metrics = {
        "precision": precision,
        "accuracy": accuracy,
        "recall": recall,
        "f1_score": f1_score,
        "miou": miou,
        "road_iou": class_ious["road"],
        "background_iou": class_ious["background"],
        "connectivity": connectivity,
    }

    print("=" * 50)
    print(f"Precision:      {precision:.4f}")
    print(f"Accuracy:       {accuracy:.4f}")
    print(f"Recall:         {recall:.4f}")
    print(f"F1 Score:       {f1_score:.4f}")
    print(f"mIoU:           {miou:.4f}")
    print(f"Road IoU:       {class_ious['road']:.4f}")
    print(f"Background IoU: {class_ious['background']:.4f}")
    print(f"Connectivity:   {connectivity:.4f}")
    print("=" * 50)

    result_file = os.path.join(output_dir, "evaluation_metrics.txt")
    with open(result_file, "w", encoding="utf-8") as handle:
        handle.write("UNet DeepGlobe evaluation metrics\n")
        handle.write("=" * 50 + "\n\n")
        handle.write(f"Prediction folder: {pred_folder}\n")
        handle.write(f"Mask folder: {mask_folder}\n")
        handle.write(f"Evaluation time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        handle.write("Basic metrics:\n")
        handle.write(f"  Precision:      {precision:.4f}\n")
        handle.write(f"  Accuracy:       {accuracy:.4f}\n")
        handle.write(f"  Recall:         {recall:.4f}\n")
        handle.write(f"  F1 Score:       {f1_score:.4f}\n\n")
        handle.write("IoU metrics:\n")
        handle.write(f"  mIoU:           {miou:.4f}\n")
        handle.write(f"  Road IoU:       {class_ious['road']:.4f}\n")
        handle.write(f"  Background IoU: {class_ious['background']:.4f}\n\n")
        handle.write("Connectivity metric:\n")
        handle.write(f"  Connectivity:   {connectivity:.4f}\n")

    print(f"Saved evaluation report to: {result_file}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UNet DeepGlobe evaluation script")
    parser.add_argument(
        "--pred_folder",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "predict"),
        help="Directory with predicted binary masks",
    )
    parser.add_argument(
        "--mask_folder",
        type=str,
        default=r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe\test\seg",
        help="Directory with ground truth masks",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"),
        help="Directory for evaluation outputs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.pred_folder):
        raise FileNotFoundError(f"Prediction folder does not exist: {args.pred_folder}")
    if not os.path.exists(args.mask_folder):
        raise FileNotFoundError(f"Mask folder does not exist: {args.mask_folder}")

    start_time = time.time()
    calculate_all_metrics(args.pred_folder, args.mask_folder, args.output_dir)
    print(f"Evaluation completed in {time.time() - start_time:.2f}s.")


if __name__ == "__main__":
    main()
