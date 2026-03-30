#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预测脚本 - 使用训练好的UNet模型对测试图像进行预测
"""

import os
import sys
import argparse
import logging
import time
from typing import Tuple, Dict

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from nets.unet import UNet


# ============================================================================
# 验证相关函数 (从 val.py 适配)
# ============================================================================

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
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    # 使用更快的细化实现
    thinned = optimized_thin(dilated)
    return thinned


def batch_calculate_connectivity(pred_folder, mask_folder, log_path='connectivity.log'):
    """批量计算连通率"""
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
            f"\nProcessing time: {time.time() - start_time:.2f}s\n"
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

            # 转换为二值矩阵（bool类型）
            mask_bin = (mask == 255)
            pred_bin = (pred == 255)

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

    print("\n" + "=" * 50)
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
    connectivity = batch_calculate_connectivity(
        pred_folder, mask_folder,
        log_path=os.path.join(output_dir or '.', 'connectivity.log')
    )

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
            f.write("UNet 模型评估指标\n")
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


# ============================================================================
# UNet预测器类
# ============================================================================

class UNetPredictor:
    """UNet预测器"""

    def __init__(self,
                 model_path: str,
                 num_classes: int = 2,
                 device: str = 'auto',
                 confidence_threshold: float = 0.5):
        """
        Args:
            model_path: 模型检查点路径
            num_classes: 类别数量
            device: 推理设备
            confidence_threshold: 置信度阈值
        """
        self.model_path = model_path
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold

        # 设置设备
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 加载模型
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

        print(f"✅ 模型加载成功: {model_path}")
        print(f"📱 设备: {self.device}")

    def _load_model(self) -> UNet:
        """加载训练好的模型"""
        try:
            # 创建UNet模型
            model = UNet(num_classes=self.num_classes)

            # 加载训练权重
            checkpoint = torch.load(self.model_path, map_location='cpu')

            # 处理不同的checkpoint格式
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint

            # 加载权重
            model.load_state_dict(state_dict, strict=True)

            print(f"✓ 成功加载模型权重")

            return model

        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            raise

    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """预处理图像"""
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")

        # 转换BGR到RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 归一化到[0, 1] - 注意：这里只除以255.0，不使用ImageNet标准化
        image = image.astype(np.float32) / 255.0

        # 转换为tensor: CHW格式
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()

        # 添加batch维度: BCHW格式
        image = image.unsqueeze(0)

        return image

    def predict_single_image(self, image_path: str) -> tuple:
        """对单张图像进行预测"""
        # 预处理
        input_tensor = self.preprocess_image(image_path)
        input_tensor = input_tensor.to(self.device)

        # 推理
        with torch.no_grad():
            output = self.model(input_tensor)

            # 对于2分类任务（背景、前景），取前景类别的概率
            if output.shape[1] == 2:
                # 使用softmax获取前景类别的概率
                prob_map = torch.softmax(output, dim=1)[0, 1].cpu().numpy()
            elif output.shape[1] == 1:
                # 单通道输出，直接应用sigmoid
                prob_map = torch.sigmoid(output[0, 0]).cpu().numpy()
            else:
                # 多类别情况，取第二个类别（道路）的概率
                prob_map = torch.softmax(output, dim=1)[0, 1].cpu().numpy()

        # 转换为0-255范围
        prob_map_uint8 = (prob_map * 255).astype(np.uint8)

        # 确保输出是1024x1024
        if prob_map_uint8.shape[0] != 1024 or prob_map_uint8.shape[1] != 1024:
            prob_map_uint8 = cv2.resize(prob_map_uint8, (1024, 1024), interpolation=cv2.INTER_LINEAR)

        # 二值化
        binary_map = (prob_map_uint8 > self.confidence_threshold * 255).astype(np.uint8) * 255

        # 确保二值图也是1024x1024
        if binary_map.shape[0] != 1024 or binary_map.shape[1] != 1024:
            binary_map = cv2.resize(binary_map, (1024, 1024), interpolation=cv2.INTER_NEAREST)

        return prob_map_uint8, binary_map, prob_map

    def create_visualization(self,
                           original_image: np.ndarray,
                           prob_map: np.ndarray,
                           binary_map: np.ndarray,
                           mask_image: np.ndarray = None) -> np.ndarray:
        """创建可视化结果"""
        # 调整图像大小一致
        target_size = (512, 512)

        # 处理原图
        if len(original_image.shape) == 3:
            original_resized = cv2.resize(original_image, target_size)
        else:
            original_resized = cv2.cvtColor(cv2.resize(original_image, target_size), cv2.COLOR_GRAY2RGB)

        # 处理概率图 - 应用colormap
        prob_colored = cv2.applyColorMap(cv2.resize(prob_map, target_size), cv2.COLORMAP_JET)

        # 处理二值图
        binary_resized = cv2.resize(binary_map, target_size)
        binary_colored = cv2.cvtColor(binary_resized, cv2.COLOR_GRAY2RGB)

        # 创建概率图叠加
        alpha = 0.6
        prob_overlay = cv2.addWeighted(original_resized, 1 - alpha, prob_colored, alpha, 0)

        # 处理标签图
        if mask_image is not None:
            if len(mask_image.shape) == 3:
                mask_resized = cv2.resize(mask_image, target_size)
            else:
                mask_resized = cv2.cvtColor(cv2.resize(mask_image, target_size), cv2.COLOR_GRAY2RGB)
            images = [original_resized, prob_colored, binary_colored, prob_overlay, mask_resized]
            titles = ['Original', 'Probability Map', 'Binary Map', 'Probability Overlay', 'Ground Truth']
        else:
            images = [original_resized, prob_colored, binary_colored, prob_overlay]
            titles = ['Original', 'Probability Map', 'Binary Map', 'Probability Overlay']

        # 创建水平拼接图
        h_space = 20  # 图像间距
        total_width = len(images) * target_size[0] + (len(images) - 1) * h_space
        total_height = target_size[1] + 60  # 额外空间放标题

        # 创建白色背景
        result = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255

        # 拼接每张图
        for i, (img, title) in enumerate(zip(images, titles)):
            x_offset = i * (target_size[0] + h_space)

            # 放置图像
            result[40:40 + target_size[1], x_offset:x_offset + target_size[0]] = img

            # 添加标题
            cv2.putText(result, title, (x_offset + target_size[0] // 2 - len(title) * 10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        return result

    def predict_batch(self,
                     input_dir: str,
                     output_dir: str,
                     mask_dir: str = None,
                     create_visuals: bool = True) -> None:
        """批量预测"""

        # 创建输出目录
        predict_dir = os.path.join(output_dir, 'predict')
        visual_dir = os.path.join(output_dir, 'visual')

        os.makedirs(predict_dir, exist_ok=True)
        if create_visuals:
            os.makedirs(visual_dir, exist_ok=True)

        # 获取所有测试图像
        image_files = [f for f in os.listdir(input_dir) if f.endswith('_sat.jpg')]
        image_files.sort()

        print(f"📁 找到 {len(image_files)} 张测试图像")

        # 处理每张图像
        for i, image_file in enumerate(tqdm(image_files, desc="预测进度")):
            try:
                # 构建路径
                image_path = os.path.join(input_dir, image_file)

                # 生成基础文件名
                base_name = image_file.replace('_sat.jpg', '')

                # 生成输出文件名
                prob_filename = f"{base_name}_prob.png"
                binary_filename = f"{base_name}_pred.png"

                # 预测
                prob_map, binary_map, prob_float = self.predict_single_image(image_path)

                # 保存概率图
                prob_path = os.path.join(predict_dir, prob_filename)
                cv2.imwrite(prob_path, prob_map)

                # 保存二值图
                binary_path = os.path.join(predict_dir, binary_filename)
                cv2.imwrite(binary_path, binary_map)

                # 创建可视化
                if create_visuals:
                    # 读取原图
                    original_image = cv2.imread(image_path)
                    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

                    # 尝试读取标签图
                    mask_image = None
                    if mask_dir and os.path.exists(mask_dir):
                        mask_path = os.path.join(mask_dir, f"{base_name}_mask.png")
                        if os.path.exists(mask_path):
                            mask_image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                            # 转换为RGB以便显示
                            mask_image = cv2.cvtColor(mask_image, cv2.COLOR_GRAY2RGB)

                    # 创建可视化图像
                    visual_result = self.create_visualization(
                        original_image, prob_map, binary_map, mask_image
                    )

                    # 保存可视化结果
                    visual_filename = f"{base_name}_visual.png"
                    visual_path = os.path.join(visual_dir, visual_filename)
                    visual_bgr = cv2.cvtColor(visual_result, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(visual_path, visual_bgr)

                if (i + 1) % 100 == 0:
                    print(f"✅ 已完成 {i + 1}/{len(image_files)} 张图像")

            except Exception as e:
                print(f"❌ 处理 {image_file} 时出错: {e}")
                continue

        print(f"🎉 预测完成！结果保存在 {output_dir}")
        if create_visuals:
            print(f"📊 可视化结果保存在 {visual_dir}")


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='UNet预测脚本')
    parser.add_argument('--model_path', type=str,
                       default='/root/tf-logs/checkpoints/best_epoch_weights.pth',
                       help='模型权重路径')
    parser.add_argument('--input_dir', type=str,
                       default='/root/autodl-fs/dataset/test/data',
                       help='输入图像目录')
    parser.add_argument('--output_dir', type=str,
                       default='/root/autodl-tmp/unet_result',
                       help='输出结果目录')
    parser.add_argument('--mask_dir', type=str,
                       default='/root/autodl-fs/dataset/test/seg',
                       help='标签目录（用于验证和可视化）')
    parser.add_argument('--device', type=str, default='auto',
                       help='推理设备 (auto/cpu/cuda)')
    parser.add_argument('--confidence_threshold', type=float, default=0.5,
                       help='置信度阈值')
    parser.add_argument('--no_visual', action='store_true',
                       help='不创建可视化结果')
    parser.add_argument('--no_eval', action='store_true',
                       help='不进行评估')

    args = parser.parse_args()

    # 设置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    print("🚀 开始UNet预测")
    print(f"📂 输入目录: {args.input_dir}")
    print(f"💾 输出目录: {args.output_dir}")
    print(f"🎯 模型: {args.model_path}")
    print(f"📊 置信度阈值: {args.confidence_threshold}")
    print("=" * 50)

    # 创建预测器
    predictor = UNetPredictor(
        model_path=args.model_path,
        num_classes=2,
        device=args.device,
        confidence_threshold=args.confidence_threshold
    )

    # 开始预测
    start_time = time.time()
    predictor.predict_batch(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        mask_dir=args.mask_dir,
        create_visuals=not args.no_visual
    )
    prediction_time = time.time() - start_time

    print(f"⏱️ 预测总耗时: {prediction_time:.2f} 秒")

    # 进行评估
    if not args.no_eval and args.mask_dir:
        print("\n" + "=" * 50)
        print("🔍 开始评估预测结果...")
        print("=" * 50)

        eval_start_time = time.time()
        metrics = calculate_all_metrics(
            pred_folder=os.path.join(args.output_dir, 'predict'),
            mask_folder=args.mask_dir,
            output_dir=args.output_dir
        )
        eval_time = time.time() - eval_start_time

        print(f"\n⏱️ 评估总耗时: {eval_time:.2f} 秒")
        print(f"⏱️ 总耗时: {prediction_time + eval_time:.2f} 秒")


if __name__ == "__main__":
    main()
