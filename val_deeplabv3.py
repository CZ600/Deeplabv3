#!/usr/bin/env python3
"""
DeepLabV3+ 评估脚本
参考 DinoUnet 的 val.py 格式
计算预测结果的评估指标：Precision, Accuracy, mIoU, 连通率等
"""

import os
import time
import numpy as np
import cv2
from PIL import Image
import argparse
from typing import Tuple, List
import logging


def optimized_thin(binary_img):
    """使用OpenCV优化的细化算法"""
    try:
        thinned = cv2.ximgproc.thinning(
            binary_img.astype(np.uint8),
            thinningType=cv2.ximgproc.THINNING_ZHANGSUEN
        )
        return thinned
    except AttributeError:
        # 如果ximgproc不可用，使用简单的形态学操作替代
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        thinned = binary_img.copy()
        for _ in range(5):  # 迭代细化
            thinned = cv2.erode(thinned, kernel)
        return thinned


def fast_thin_image(image_path):
    """优化后的标签图像处理流程"""
    # 使用更快的图像读取方式
    im = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(f"无法读取图像文件: {image_path}")

    # 使用OpenCV进行二值化和形态学操作
    _, binary = cv2.threshold(im, 128, 255, cv2.THRESH_BINARY)

    # 优化结构元素创建
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    # 使用更快的细化实现
    thinned = optimized_thin(dilated)
    return thinned


def batch_calculate_connectivity(pred_folder, mask_folder, log_path='connectivity.log'):
    """批量处理优化版本"""
    start_time = time.time()
    ratio_list = np.array([], dtype=np.float32)
    valid_pairs = 0

    # 使用生成器表达式减少内存占用
    pred_files = (f for f in os.listdir(pred_folder) if f.endswith('_pred.png'))

    with open(log_path, 'w') as log_file, \
         np.errstate(divide='ignore', invalid='ignore'):

        for pred_file in pred_files:
            base_name = pred_file[:-9]
            mask_file = f"{base_name}_mask.png"
            mask_path = os.path.join(mask_folder, mask_file)
            pred_path = os.path.join(pred_folder, pred_file)

            if not os.path.exists(mask_path):
                continue  # 跳过缺失文件

            try:
                # 并行处理图像读取
                pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
                if pred is None:
                    continue

                # 同时处理二值化和阈值处理
                pred_bin = cv2.threshold(pred, 128, 255, cv2.THRESH_BINARY)[1]

                # 处理标签图像
                thinned_gt = fast_thin_image(mask_path)

                if pred_bin.shape != thinned_gt.shape:
                    pred_bin = cv2.resize(pred_bin, (thinned_gt.shape[1], thinned_gt.shape[0]), interpolation=cv2.INTER_NEAREST)

                # 使用位运算加速像素统计
                valid_gt = np.count_nonzero(thinned_gt)
                if valid_gt == 0:
                    continue

                # 使用矩阵运算代替逐元素操作
                matched = cv2.bitwise_and(thinned_gt, pred_bin)
                ratio = np.count_nonzero(matched) / valid_gt

                ratio_list = np.append(ratio_list, ratio)
                valid_pairs += 1

                # 缓存日志减少IO操作
                log_line = f"{base_name}: {ratio:.4f}\n"
                log_file.write(log_line)

            except Exception as e:
                print(f"Error processing {pred_file}: {str(e)}")
                continue

        # 向量化计算统计结果
        avg_ratio = np.mean(ratio_list) if ratio_list.size > 0 else 0.0
        summary = (
            f"\nProcessing time: {time.time()-start_time:.2f}s\n"
            f"Valid pairs: {valid_pairs}\n"
            f"Average connectivity: {avg_ratio:.4f}\n"
        )
        log_file.write(summary)
        print(summary)

    return avg_ratio


def calculate_basic_metrics(pred_folder: str, mask_folder: str) -> Tuple[float, float, float, float, float]:
    """
    计算基本的分割指标

    Returns:
        miou, accuracy, precision, recall, f1_score
    """
    # 初始化统计变量
    tp_total = fp_total = fn_total = tn_total = 0

    # 遍历文件夹中的所有文件
    pred_files = [f for f in os.listdir(pred_folder) if f.endswith('_pred.png')]

    print(f"📊 开始计算基本指标，共 {len(pred_files)} 张预测图")

    for filename in pred_files:
        # 构建对应的mask文件名
        base_name = filename.replace('_pred.png', '')
        mask_filename = f"{base_name}_mask.png"

        pred_path = os.path.join(pred_folder, filename)
        mask_path = os.path.join(mask_folder, mask_filename)

        if not os.path.exists(mask_path):
            print(f"Warning: Missing mask file for {filename}")
            continue

        try:
            # 读取并处理图像
            mask = np.array(Image.open(mask_path))
            pred = np.array(Image.open(pred_path))

            # 处理可能的3通道图像
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]
            if len(pred.shape) == 3:
                pred = pred[:, :, 0]

            # 尺寸不一致时，对预测结果做对齐（避免因为输出尺寸不同导致指标失真/报错）
            if pred.shape != mask.shape:
                pred = cv2.resize(pred, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)

            # 转换为二值矩阵（容忍 0/255 之外的值）
            mask_bin = (mask > 128)
            pred_bin = (pred > 128)

            # 计算混淆矩阵
            tp = np.sum(pred_bin & mask_bin)
            fp = np.sum(pred_bin & ~mask_bin)
            fn = np.sum(~pred_bin & mask_bin)
            tn = np.sum(~pred_bin & ~mask_bin)

            # 累加统计值
            tp_total += tp
            fp_total += fp
            fn_total += fn
            tn_total += tn

        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")
            continue

    # 计算最终指标
    epsilon = 1e-10  # 防止除以0

    # 原有指标计算
    iou_road = tp_total / (tp_total + fp_total + fn_total + epsilon)
    iou_background = tn_total / (tn_total + fp_total + fn_total + epsilon)
    miou = (iou_road + iou_background) / 2
    accuracy = (tp_total + tn_total) / (tp_total + tn_total + fp_total + fn_total + epsilon)

    print("混淆矩阵统计:")
    print(f"TP: {tp_total}")
    print(f"FP: {fp_total}")
    print(f"FN: {fn_total}")
    print(f"TN: {tn_total}")
    print(f"Total: {tp_total + fp_total + fn_total + tn_total}")

    # 新增指标计算
    precision = tp_total / (tp_total + fp_total + epsilon)
    recall = tp_total / (tp_total + fn_total + epsilon)
    f1_score = 2 * (precision * recall) / (precision + recall + epsilon)

    return miou, accuracy, precision, recall, f1_score


def calculate_iou_per_class(pred_folder: str, mask_folder: str) -> dict:
    """计算每个类别的IoU"""
    class_ious = {}

    pred_files = [f for f in os.listdir(pred_folder) if f.endswith('_pred.png')]

    # 统计变量
    road_intersection = 0
    road_union = 0
    background_intersection = 0
    background_union = 0

    for filename in pred_files:
        base_name = filename.replace('_pred.png', '')
        mask_filename = f"{base_name}_mask.png"

        pred_path = os.path.join(pred_folder, filename)
        mask_path = os.path.join(mask_folder, mask_filename)

        if not os.path.exists(mask_path):
            continue

        try:
            pred = np.array(Image.open(pred_path))
            mask = np.array(Image.open(mask_path))

            if len(pred.shape) == 3:
                pred = pred[:, :, 0]
            if len(mask.shape) == 3:
                mask = mask[:, :, 0]

            if pred.shape != mask.shape:
                pred = cv2.resize(pred, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)

            # 二值化
            pred_bin = (pred > 128).astype(np.uint8)
            mask_bin = (mask > 128).astype(np.uint8)

            # 道路类别 (1)
            road_pred = pred_bin
            road_mask = mask_bin
            road_intersection += np.sum(road_pred & road_mask)
            road_union += np.sum(road_pred | road_mask)

            # 背景类别 (0)
            bg_pred = 1 - pred_bin
            bg_mask = 1 - mask_bin
            background_intersection += np.sum(bg_pred & bg_mask)
            background_union += np.sum(bg_pred | bg_mask)

        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")
            continue

    epsilon = 1e-10
    road_iou = road_intersection / (road_union + epsilon)
    background_iou = background_intersection / (background_union + epsilon)

    class_ious = {
        'road': road_iou,
        'background': background_iou,
        'miou': (road_iou + background_iou) / 2
    }

    return class_ious


def calculate_all_metrics(pred_folder: str, mask_folder: str, output_dir: str = None) -> dict:
    """计算所有评估指标"""

    print("🔍 开始计算评估指标...")
    print(f"📂 预测文件夹: {pred_folder}")
    print(f"📂 标签文件夹: {mask_folder}")
    print("=" * 50)

    # 计算基本指标
    print("📈 计算基本指标 (Precision, Accuracy, mIoU, F1)...")
    miou, accuracy, precision, recall, f1 = calculate_basic_metrics(pred_folder, mask_folder)

    # 计算每个类别的IoU
    print("\n📊 计算各类别IoU...")
    class_ious = calculate_iou_per_class(pred_folder, mask_folder)

    # 计算连通率
    print("\n🔗 计算连通率...")
    connectivity_log = os.path.join(output_dir or '.', 'connectivity.log')
    connectivity = batch_calculate_connectivity(pred_folder, mask_folder, log_path=connectivity_log)

    # 汇总所有指标
    metrics = {
        'precision': precision,
        'accuracy': accuracy,
        'recall': recall,
        'f1_score': f1,
        'miou': miou,
        'road_iou': class_ious['road'],
        'background_iou': class_ious['background'],
        'connectivity': connectivity
    }

    # 打印结果
    print("\n" + "=" * 50)
    print("🎉 评估指标计算完成！")
    print("=" * 50)
    print(f"🎯 Precision (精确率): {precision:.4f}")
    print(f"🎯 Accuracy (准确率):  {accuracy:.4f}")
    print(f"🎯 Recall (召回率):    {recall:.4f}")
    print(f"🎯 F1 Score:           {f1:.4f}")
    print(f"🎯 mIoU:               {miou:.4f}")
    print(f"🎯 Road IoU:           {class_ious['road']:.4f}")
    print(f"🎯 Background IoU:     {class_ious['background']:.4f}")
    print(f"🎯 Connectivity (连通率): {connectivity:.4f}")
    print("=" * 50)

    # 保存结果到文件
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        result_file = os.path.join(output_dir, 'evaluation_metrics.txt')

        with open(result_file, 'w', encoding='utf-8') as f:
            f.write("DeepLabV3+ 模型评估指标\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"预测文件夹: {pred_folder}\n")
            f.write(f"标签文件夹: {mask_folder}\n")
            f.write(f"评估时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("基本指标:\n")
            f.write(f"  Precision (精确率): {precision:.4f}\n")
            f.write(f"  Accuracy (准确率):  {accuracy:.4f}\n")
            f.write(f"  Recall (召回率):    {recall:.4f}\n")
            f.write(f"  F1 Score:           {f1:.4f}\n\n")

            f.write("IoU指标:\n")
            f.write(f"  mIoU:               {miou:.4f}\n")
            f.write(f"  Road IoU:           {class_ious['road']:.4f}\n")
            f.write(f"  Background IoU:     {class_ious['background']:.4f}\n\n")

            f.write("连通性指标:\n")
            f.write(f"  Connectivity:       {connectivity:.4f}\n")

        print(f"📄 结果已保存到: {result_file}")

    return metrics


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='计算DeepLabV3+预测结果的评估指标')
    parser.add_argument('--pred_folder', type=str,
                       default='/root/autodl-tmp/DeeplabV3/output_prediction/predictions',
                       help='预测结果文件夹')
    parser.add_argument('--mask_folder', type=str,
                       default='/root/autodl-fs/Deepglobe/deepglobe/test/seg',
                       help='真实标签文件夹')
    parser.add_argument('--output_dir', type=str,
                       default='/root/autodl-tmp/DeeplabV3/output_prediction/',
                       help='输出结果文件夹')

    args = parser.parse_args()

    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # 检查文件夹是否存在
    if not os.path.exists(args.pred_folder):
        print(f"❌ 预测文件夹不存在: {args.pred_folder}")
        return

    if not os.path.exists(args.mask_folder):
        print(f"❌ 标签文件夹不存在: {args.mask_folder}")
        return

    # 计算所有指标
    start_time = time.time()
    metrics = calculate_all_metrics(args.pred_folder, args.mask_folder, args.output_dir)
    end_time = time.time()

    print(f"\n⏱️ 评估总耗时: {end_time - start_time:.2f} 秒")


if __name__ == "__main__":
    main()
