#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DinoUNet Post-Processing Module
可学习的道路分割后处理神经网络模块
模拟区域生长算法的效果，但完全可微分和端到端训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class AdaptiveThresholdModule(nn.Module):
    """自适应阈值模块 - 学习最优的概率阈值"""
    def __init__(self, in_channels=2, hidden_channels=32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, hidden_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels, 1, 1)
        self.sigmoid = nn.Sigmoid()
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)

    def forward(self, prob_map):
        """
        输入: prob_map [B, C, H, W] 范围[0,1] (经过softmax后)
        输出: adaptive_threshold [B, 1, H, W] 范围[0,1]
        """
        # 对于多类别输入，先取前景类概率
        if prob_map.shape[1] > 1:
            # 假设前景是第二个通道 (index 1)
            prob = prob_map[:, 1:2, :, :]
        else:
            prob = prob_map

        x = F.relu(self.bn1(self.conv1(prob)))
        x = F.relu(self.bn2(self.conv2(x)))
        threshold_map = self.sigmoid(self.conv3(x))
        return threshold_map


class BoundaryAwareModule(nn.Module):
    """边界感知模块 - 学习识别真实边界vs内部波动"""
    def __init__(self, in_channels=2, out_channels=16):
        super().__init__()
        # 我们总是从多类别概率图中提取前景类概率，所以实际输入是1通道
        # 多尺度梯度特征提取
        self.grad_conv1 = nn.Conv2d(1, out_channels, 3, padding=1)
        self.grad_conv2 = nn.Conv2d(1, out_channels, 5, padding=2)
        self.grad_conv3 = nn.Conv2d(1, out_channels, 7, padding=3)

        # 融合
        self.fusion = nn.Conv2d(out_channels * 3, out_channels, 1)
        self.boundary_score = nn.Conv2d(out_channels, 1, 1)
        self.bn_fusion = nn.BatchNorm2d(out_channels)

    def forward(self, prob_map):
        """
        输入: prob_map [B, C, H, W]
        输出: boundary_confidence [B, 1, H, W] 越大表示越可能是真实边界
        """
        # 对于多类别输入，先取前景类概率
        if prob_map.shape[1] > 1:
            prob = prob_map[:, 1:2, :, :]
        else:
            prob = prob_map

        # 计算多尺度梯度特征
        g1 = F.relu(self.grad_conv1(prob))
        g2 = F.relu(self.grad_conv2(prob))
        g3 = F.relu(self.grad_conv3(prob))

        # 融合多尺度特征
        fused = torch.cat([g1, g2, g3], dim=1)
        features = F.relu(self.bn_fusion(self.fusion(fused)))

        # 输出边界置信度
        boundary = torch.sigmoid(self.boundary_score(features))
        return boundary


class LinearAttentionModule(nn.Module):
    """
    线性注意力模块 - 使用核技巧将复杂度从O(N²)降到O(N)
    基于论文 "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"
    """
    def __init__(self, hidden_channels=32, num_heads=4, eps=1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.head_dim = hidden_channels // num_heads
        self.eps = eps

        assert hidden_channels % num_heads == 0, "hidden_channels必须能被num_heads整除"

        # Query: 来自当前mask
        self.query_conv = nn.Conv2d(1, hidden_channels, 1)
        # Key, Value: 来自概率图和边界图的组合
        self.key_conv = nn.Conv2d(2, hidden_channels, 1)
        self.value_conv = nn.Conv2d(2, hidden_channels, 1)

        # 输出投影
        self.out_conv = nn.Conv2d(hidden_channels, hidden_channels, 1)
        self.norm = nn.BatchNorm2d(hidden_channels)

    def elu_feature_map(self, x):
        """
        ELU特征映射函数: φ(x) = elu(x) + 1
        确保特征值为正，用于核近似
        """
        return F.elu(x) + 1

    def forward(self, current_mask, prob_map, boundary_map):
        """
        线性注意力前向传播

        标准注意力: Attention(Q,K,V) = softmax(QK^T)V  [复杂度 O(N²D)]
        线性注意力: Attention(Q,K,V) = φ(Q)(φ(K)^T V) / φ(Q)φ(K)^T  [复杂度 O(ND²)]

        输入:
            current_mask: [B, 1, H, W]
            prob_map: [B, 1, H, W]
            boundary_map: [B, 1, H, W]
        输出:
            attended_features: [B, hidden_channels, H, W]
        """
        B, _, H, W = current_mask.shape
        N = H * W  # 序列长度

        # 生成Q, K, V
        Q = self.query_conv(current_mask)  # [B, C, H, W]
        context = torch.cat([prob_map, boundary_map], dim=1)
        K = self.key_conv(context)  # [B, C, H, W]
        V = self.value_conv(context)  # [B, C, H, W]

        # 重塑为序列格式 [B, C, H, W] -> [B, heads, N, head_dim]
        Q = Q.view(B, self.num_heads, self.head_dim, N).transpose(2, 3)  # [B, heads, N, head_dim]
        K = K.view(B, self.num_heads, self.head_dim, N).transpose(2, 3)  # [B, heads, N, head_dim]
        V = V.view(B, self.num_heads, self.head_dim, N).transpose(2, 3)  # [B, heads, N, head_dim]

        # 应用特征映射 φ(·)
        Q = self.elu_feature_map(Q)  # [B, heads, N, head_dim]
        K = self.elu_feature_map(K)  # [B, heads, N, head_dim]

        # 线性注意力计算
        # 步骤1: 计算 K^T V (复杂度 O(ND²))
        KV = torch.matmul(K.transpose(-2, -1), V)  # [B, heads, head_dim, head_dim]

        # 步骤2: 计算归一化项 K^T 1 (复杂度 O(ND))
        K_sum = K.sum(dim=2, keepdim=True)  # [B, heads, 1, head_dim]

        # 步骤3: 计算 Q(K^T V) (复杂度 O(ND²))
        QKV = torch.matmul(Q, KV)  # [B, heads, N, head_dim]

        # 步骤4: 归一化 Q K^T (复杂度 O(ND))
        QK = torch.matmul(Q, K_sum.transpose(-2, -1))  # [B, heads, N, 1]
        QK = QK + self.eps  # 避免除零

        # 步骤5: 最终输出
        out = QKV / QK  # [B, heads, N, head_dim]

        # 合并多头并重塑回图像格式
        out = out.transpose(2, 3).contiguous()  # [B, heads, head_dim, N]
        out = out.view(B, self.hidden_channels, H, W)  # [B, C, H, W]

        # 输出投影
        out = self.out_conv(out)
        out = self.norm(out)

        return out

class RegionGrowingIterationModule_v1(nn.Module):
    """
    区域生长迭代模块 - 可微分的扩散过程
    模拟像素间的连通性判断和区域扩展
    """
    def __init__(self, hidden_channels=32):
        super().__init__()
        # 输入: [当前mask, 概率图, 边界图]
        in_channels = 3  # current_mask + prob_map + boundary_map
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels, 1, 1)

        # 用于控制扩散强度的门控机制
        self.gate = nn.Conv2d(hidden_channels, 1, 1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)

    def forward(self, current_mask, prob_map, boundary_map):
        """
        输入:
            current_mask: [B, 1, H, W] 当前的分割mask
            prob_map: [B, 1, H, W] 原始概率图
            boundary_map: [B, 1, H, W] 边界置信度
        输出:
            updated_mask: [B, 1, H, W] 更新后的mask
        """
        # 拼接特征
        x = torch.cat([current_mask, prob_map, boundary_map], dim=1)

        # 特征提取
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        # 生成更新量
        update = torch.sigmoid(self.conv3(x))
        gate_value = torch.sigmoid(self.gate(x))

        # 门控更新：只在非边界且概率高的地方扩展
        updated_mask = current_mask + gate_value * update * (1 - boundary_map)
        updated_mask = torch.clamp(updated_mask, 0, 1)

        return updated_mask

class RegionGrowingIterationModule(nn.Module):
    """
    区域生长迭代模块 - 使用线性注意力机制
    结合全局关联和局部扩散，模拟区域生长过程
    """
    def __init__(self, hidden_channels=32, num_heads=4):
        super().__init__()

        # 线性注意力模块 - 保留全局关联建模
        self.linear_attention = LinearAttentionModule(
            hidden_channels=hidden_channels,
            num_heads=num_heads
        )

        # 特征融合（注意力特征 + 原始特征）
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(hidden_channels + 3, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU()
        )

        # 更新预测
        self.update_conv = nn.Conv2d(hidden_channels, 1, 1)
        self.gate_conv = nn.Conv2d(hidden_channels, 1, 1)

    def forward(self, current_mask, prob_map, boundary_map):
        """
        输入:
            current_mask: [B, 1, H, W] 当前的分割mask
            prob_map: [B, 1, H, W] 原始概率图
            boundary_map: [B, 1, H, W] 边界置信度
        输出:
            updated_mask: [B, 1, H, W] 更新后的mask
        """
        # 1. 线性注意力特征提取 - 保留全局关联
        attn_features = self.linear_attention(current_mask, prob_map, boundary_map)

        # 2. 特征融合
        all_features = torch.cat([attn_features, current_mask, prob_map, boundary_map], dim=1)
        fused_features = self.fusion_conv(all_features)

        # 3. 生成更新量和门控值
        update = torch.sigmoid(self.update_conv(fused_features))
        gate_value = torch.sigmoid(self.gate_conv(fused_features))

        # 4. 门控更新策略：只在非边界区域扩展
        # 简化版本：只使用边界抑制，不使用概率提升
        boundary_suppress = (1 - boundary_map)

        updated_mask = current_mask + gate_value * update * boundary_suppress
        updated_mask = torch.clamp(updated_mask, 0, 1)

        return updated_mask


class MorphologicalModule(nn.Module):
    """
    形态学操作模块 - 可微分的闭运算和空洞填充
    使用可学习的卷积核来模拟形态学操作
    """
    def __init__(self, kernel_size=5, blend_strength=0.35):
        super().__init__()
        self.kernel_size = kernel_size
        self.blend_strength = blend_strength

        # 可学习的膨胀和腐蚀核
        self.dilation_conv = nn.Conv2d(1, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.erosion_conv = nn.Conv2d(1, 1, kernel_size, padding=kernel_size//2, bias=False)

        # 初始化为圆形核
        self._init_morphological_kernels()

    def _init_morphological_kernels(self):
        """初始化为类似形态学的圆形核"""
        kernel = torch.zeros(1, 1, self.kernel_size, self.kernel_size)
        center = self.kernel_size // 2
        for i in range(self.kernel_size):
            for j in range(self.kernel_size):
                if (i - center) ** 2 + (j - center) ** 2 <= (center ** 2):
                    kernel[0, 0, i, j] = 1.0

        kernel = kernel / kernel.sum()
        with torch.no_grad():
            self.dilation_conv.weight.copy_(kernel)
            self.erosion_conv.weight.copy_(kernel)

    def forward(self, mask):
        """
        输入: mask [B, 1, H, W]
        输出: closed_mask [B, 1, H, W]
        """
        # 膨胀（可微分）- 降低放大系数防止过度扩展
        dilated = torch.sigmoid(self.dilation_conv(mask) * 3)

        # 腐蚀（可微分）- 降低放大系数
        eroded = torch.sigmoid(self.erosion_conv(dilated) * 3 - 1.5)

        strength = float(min(max(self.blend_strength, 0.0), 1.0))
        return torch.clamp(mask + strength * (eroded - mask), 0.0, 1.0)


class DirectionAwareBridgeModule(nn.Module):
    """
    Lightweight direction-aware bridge to improve connectivity without widening roads.
    """
    def __init__(self, kernel_size=9, bridge_strength=0.35):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd and >= 3, got {kernel_size}")
        self.kernel_size = kernel_size
        self.bridge_strength = bridge_strength
        self.register_buffer("direction_kernels", self._build_directional_kernels(kernel_size))
        self.gate_conv = nn.Conv2d(2, 1, kernel_size=1, bias=True)

    @staticmethod
    def _build_directional_kernels(kernel_size):
        directions = [
            (1, 0), (1, -1), (0, -1), (-1, -1),
            (-1, 0), (-1, 1), (0, 1), (1, 1),
        ]
        center = kernel_size // 2
        radius = center
        kernels = torch.zeros(len(directions), 1, kernel_size, kernel_size, dtype=torch.float32)
        for d_idx, (dx, dy) in enumerate(directions):
            for step in range(1, radius + 1):
                x = int(round(center + step * dx))
                y = int(round(center + step * dy))
                if 0 <= x < kernel_size and 0 <= y < kernel_size:
                    kernels[d_idx, 0, y, x] = 1.0
        norm = kernels.sum(dim=(2, 3), keepdim=True).clamp(min=1.0)
        return kernels / norm

    def forward(self, current_mask, foreground_prob, boundary_map):
        directional_response = F.conv2d(
            current_mask,
            self.direction_kernels,
            padding=self.kernel_size // 2
        )  # [B, 8, H, W]
        opposite_idx = [4, 5, 6, 7, 0, 1, 2, 3]
        opposite_response = directional_response[:, opposite_idx, :, :]
        pair_evidence = directional_response * opposite_response
        bridge_evidence = pair_evidence.max(dim=1, keepdim=True).values

        uncertainty = 1.0 - torch.abs(2.0 * foreground_prob - 1.0)
        gate_input = torch.cat([foreground_prob, 1.0 - boundary_map], dim=1)
        gate = torch.sigmoid(self.gate_conv(gate_input))

        candidate = bridge_evidence * uncertainty * (1.0 - boundary_map) * gate
        strength = float(min(max(self.bridge_strength, 0.0), 1.0))
        bridge_delta = strength * candidate * (1.0 - current_mask)
        return torch.clamp(current_mask + bridge_delta, 0.0, 1.0)


class NeuralRoadPostProcessor(nn.Module):
    """
    优化的神经网络后处理模块
    使用线性注意力机制，平衡全局关联和局部细节
    """
    def __init__(self,
                 num_classes=2,
                 num_iterations=3,
                 hidden_channels=32,
                 num_heads=4,
                 use_morphology=True,
                 soft_threshold_temperature=0.1,
                 morphology_blend_strength=0.35,
                 use_direction_bridge=True,
                 bridge_kernel_size=9,
                 bridge_strength=0.35,
                 extra_feature_channels=0):
        """
        参数:
            num_classes: 类别数量
            num_iterations: 区域生长迭代次数（减少到3，降低过度扩展）
            hidden_channels: 隐藏层通道数
            num_heads: 兼容保留参数（v1 区域生长模块中不再使用）
            use_morphology: 是否使用形态学后处理
        """
        super().__init__()

        self.num_classes = num_classes
        self.num_iterations = num_iterations
        self.use_morphology = use_morphology
        self.soft_threshold_temperature = max(float(soft_threshold_temperature), 1e-4)
        self.use_direction_bridge = use_direction_bridge
        self.extra_feature_channels = max(0, int(extra_feature_channels))

        # 各个子模块
        self.adaptive_threshold = AdaptiveThresholdModule(
            in_channels=num_classes, hidden_channels=hidden_channels
        )
        self.boundary_detector = BoundaryAwareModule(
            in_channels=num_classes, out_channels=hidden_channels
        )

        # 区域生长迭代模块：切换到 v1 方案
        self.region_growing = RegionGrowingIterationModule_v1(
            hidden_channels=hidden_channels
        )

        # 形态学后处理 - kernel_size=5，减小膨胀范围
        if use_morphology:
            self.morphology = MorphologicalModule(
                kernel_size=5,
                blend_strength=morphology_blend_strength
            )

        if use_direction_bridge:
            self.direction_bridge = DirectionAwareBridgeModule(
                kernel_size=bridge_kernel_size,
                bridge_strength=bridge_strength
            )

        # 最终细化 - 直接输出2通道（背景和道路logits）
        refine_in_channels = 2 + self.extra_feature_channels
        self.refine = nn.Sequential(
            nn.Conv2d(refine_in_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 2, 1, bias=True)  # 直接输出2个通道：背景和道路
        )

        # 正常初始化最后一层
        nn.init.kaiming_normal_(self.refine[-1].weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, logits, extra_features=None):
        """
        前向传播

        输入:
            logits: [B, num_classes, H, W] UNet输出的logits

        输出:
            refined_logits: [B, num_classes, H, W] 后处理后的分割logits
        """
        # 将logits转换为概率
        prob_map = F.softmax(logits, dim=1)  # [B, num_classes, H, W]

        # 取前景类概率用于后续处理
        if self.num_classes > 1:
            foreground_prob = prob_map[:, 1:2, :, :]  # [B, 1, H, W]
        else:
            foreground_prob = prob_map

        # 1. 自适应阈值生成初始mask
        threshold_map = self.adaptive_threshold(prob_map)  # [B, 1, H, W]
        current_mask = torch.sigmoid(
            (foreground_prob - threshold_map) / self.soft_threshold_temperature
        )

        # 2. 边界检测
        boundary_map = self.boundary_detector(prob_map)  # [B, 1, H, W]

        # 3. 迭代区域生长 - 使用线性注意力（集成在模块中）
        for i in range(self.num_iterations):
            current_mask = self.region_growing(current_mask, foreground_prob, boundary_map)

        # 4. 形态学闭运算（填充空洞）
        if self.use_morphology:
            current_mask = self.morphology(current_mask)
        if self.use_direction_bridge:
            current_mask = self.direction_bridge(current_mask, foreground_prob, boundary_map)

        # 5. 最终细化 - 直接输出2通道的logits
        # 将处理后的mask与原始概率图和压缩后的结构特征结合
        final_inputs = [current_mask, foreground_prob]
        if self.extra_feature_channels > 0:
            if extra_features is None:
                extra_features = logits.new_zeros(
                    logits.shape[0],
                    self.extra_feature_channels,
                    logits.shape[2],
                    logits.shape[3],
                )
            final_inputs.append(extra_features)
        final_input = torch.cat(final_inputs, dim=1)
        refined_logits = self.refine(final_input)  # [B, 2, H, W] 直接输出背景和道路的logits

        return refined_logits

    def get_loss(self, logits, gt_mask, extra_features=None, use_dice=True, use_boundary=True, weight_focal=1.0, weight_dice=1.0, weight_boundary=0.5,
                 focal_alpha=None, focal_gamma=2.0):
        """
        计算训练损失 - 使用Focal Loss替代CE Loss

        参数:
            logits: [B, num_classes, H, W] UNet输出的logits
            gt_mask: [B, H, W] 或 [B, 1, H, W] 真值标签
            use_dice: 是否使用Dice Loss
            use_boundary: 是否使用边界损失
            weight_focal: Focal损失权重（替代原来的weight_ce）
            weight_dice: Dice损失权重
            weight_boundary: 边界损失权重
            focal_alpha: Focal Loss的alpha参数（类别权重），None表示均匀权重
            focal_gamma: Focal Loss的gamma参数（聚焦参数），默认2.0

        返回:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """
        # 前向传播
        refined_logits = self.forward(logits, extra_features=extra_features)

        # 确保gt_mask形状正确
        if gt_mask.dim() == 3:
            gt_mask = gt_mask.unsqueeze(1)
        if gt_mask.shape[1] == 1:
            # 转换为one-hot编码
            gt_one_hot = F.one_hot(gt_mask.squeeze(1).long(), num_classes=self.num_classes)
            gt_one_hot = gt_one_hot.permute(0, 3, 1, 2).float()
        else:
            gt_one_hot = gt_mask.float()

        # 1. Focal Loss (替代CE Loss)
        focal_loss = self._focal_loss(refined_logits, gt_mask, alpha=focal_alpha, gamma=focal_gamma)

        # 2. Dice Loss
        dice_loss = 0
        if use_dice:
            dice_loss = self._dice_loss(refined_logits, gt_one_hot)

        # 3. 边界损失（强调边界准确性）
        boundary_loss = 0
        if use_boundary:
            boundary_loss = self._boundary_loss(refined_logits, gt_one_hot)

        # 总损失
        total_loss = weight_focal * focal_loss + weight_dice * dice_loss + weight_boundary * boundary_loss

        loss_dict = {
            'total': total_loss.item(),
            'focal': focal_loss.item(),
            'dice': dice_loss.item() if use_dice else 0,
            'boundary': boundary_loss.item() if use_boundary else 0
        }

        return total_loss, loss_dict

    def _focal_loss(self, pred_logits, target, alpha=None, gamma=2.0):
        """
        Focal Loss - 替代CrossEntropyLoss
        FL(p_t) = -alpha_t * (1-p_t)^gamma * log(p_t)

        参数:
            pred_logits: [B, num_classes, H, W] 模型输出的logits
            target: [B, H, W] 或 [B, 1, H, W] 真值标签（类别索引）
            alpha: 类别权重，如果为None则使用均匀权重
            gamma: 聚焦参数，默认为2.0
        """
        # 计算softmax概率
        pred_prob = F.softmax(pred_logits, dim=1)  # [B, num_classes, H, W]

        # 处理target形状
        if target.dim() == 3:
            target = target.unsqueeze(1)  # [B, 1, H, W]
        if target.shape[1] == 1:
            target = target.squeeze(1).long()  # [B, H, W]

        # 创建one-hot编码
        num_classes = pred_prob.shape[1]
        target_one_hot = F.one_hot(target, num_classes=num_classes)  # [B, H, W, num_classes]
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()  # [B, num_classes, H, W]

        # 获取对每个类别的概率
        # 对于每个像素，取其对应类别的预测概率
        pt = (pred_prob * target_one_hot).sum(dim=1)  # [B, H, W]

        # 计算log概率
        log_pt = torch.log(torch.clamp(pt, min=1e-8))

        # 如果没有提供alpha，使用均匀权重
        if alpha is None:
            alpha = torch.ones(num_classes, device=pred_logits.device)
        elif not isinstance(alpha, torch.Tensor):
            alpha = torch.tensor(alpha, device=pred_logits.device)

        # 获取每个像素对应的alpha权重
        # target是类别索引，需要转换为alpha的索引
        alpha_t = alpha[target]  # [B, H, W]

        # 计算Focal Loss
        focal_loss = -alpha_t * (1 - pt) ** gamma * log_pt

        return focal_loss.mean()

    def _dice_loss(self, pred_logits, target_one_hot, smooth=1e-6):
        """Dice Loss - 增加数值稳定性"""
        pred_prob = F.softmax(pred_logits, dim=1)

        # 展平
        pred_flat = pred_prob.contiguous().view(pred_prob.shape[0], pred_prob.shape[1], -1)
        target_flat = target_one_hot.contiguous().view(target_one_hot.shape[0], target_one_hot.shape[1], -1)

        intersection = (pred_flat * target_flat).sum(dim=2)
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2)

        # 计算每个类别的dice，然后平均（使用更大的smooth值防止NaN）
        dice_per_class = (2. * intersection + smooth) / (union + smooth + 1e-6)
        dice_loss = 1 - dice_per_class.mean()

        return dice_loss

    def _boundary_loss(self, pred_logits, target_one_hot):
        """边界损失 - 使用Sobel算子提取边界（数值稳定版本）"""
        pred_prob = F.softmax(pred_logits, dim=1)

        # Sobel算子
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               dtype=torch.float32, device=pred_logits.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               dtype=torch.float32, device=pred_logits.device).view(1, 1, 3, 3)

        # 对前景类计算边界
        if pred_prob.shape[1] > 1:
            pred_fg = pred_prob[:, 1:2, :, :]
            target_fg = target_one_hot[:, 1:2, :, :]
        else:
            pred_fg = pred_prob
            target_fg = target_one_hot

        # 计算梯度
        pred_grad_x = F.conv2d(pred_fg, sobel_x, padding=1)
        pred_grad_y = F.conv2d(pred_fg, sobel_y, padding=1)
        # 使用 epsilon + sqrt 防止 NaN
        pred_boundary = torch.sqrt(pred_grad_x ** 2 + pred_grad_y ** 2 + 1e-8)

        target_grad_x = F.conv2d(target_fg, sobel_x, padding=1)
        target_grad_y = F.conv2d(target_fg, sobel_y, padding=1)
        target_boundary = torch.sqrt(target_grad_x ** 2 + target_grad_y ** 2 + 1e-8)

        # 边界的L1损失
        boundary_loss = F.l1_loss(pred_boundary, target_boundary)

        return boundary_loss


class DinoUNetWithPostProcessor(nn.Module):
    """
    完整的道路分割模型 = DinoUNet + 优化的后处理模块
    """
    def __init__(self, dinounet_model, num_classes=2, enable_postprocessor=True,
                 num_iterations=3, hidden_channels=32, num_heads=4, use_morphology=True,
                 soft_threshold_temperature=0.1,
                 morphology_blend_strength=0.35,
                 use_direction_bridge=True,
                 bridge_kernel_size=9,
                 bridge_strength=0.35,
                 postprocessor_loss_weight=0.3):
        """
        参数:
            dinounet_model: 预训练的DinoUNet模型
            num_classes: 类别数量
            enable_postprocessor: 是否启用后处理模块
            num_iterations: 区域生长迭代次数（默认3，降低过度扩展）
            hidden_channels: 隐藏层通道数
            num_heads: 注意力头数
            use_morphology: 是否使用形态学后处理
            postprocessor_loss_weight: 后处理损失权重 (相对于UNet损失)
        """
        super().__init__()
        self.dinounet = dinounet_model
        self.num_classes = num_classes
        self.enable_postprocessor = enable_postprocessor
        self.postprocessor_active = bool(enable_postprocessor)
        self.postprocessor_loss_weight = postprocessor_loss_weight
        self.context_channels_per_source = max(4, hidden_channels // 4)
        self.decoder_context_adapter = None
        self.skip_context_adapter = None

        encoder_output_channels = getattr(
            getattr(dinounet_model, "encoder", None), "output_channels", None
        )
        extra_feature_channels = 0
        if isinstance(encoder_output_channels, (list, tuple)) and len(encoder_output_channels) > 0:
            top_feature_channels = int(encoder_output_channels[0])
            self.decoder_context_adapter = nn.Sequential(
                nn.Conv2d(top_feature_channels, self.context_channels_per_source, 1, bias=False),
                nn.BatchNorm2d(self.context_channels_per_source),
                nn.ReLU(inplace=True),
            )
            self.skip_context_adapter = nn.Sequential(
                nn.Conv2d(top_feature_channels, self.context_channels_per_source, 1, bias=False),
                nn.BatchNorm2d(self.context_channels_per_source),
                nn.ReLU(inplace=True),
            )
            extra_feature_channels = self.context_channels_per_source * 2

        # 创建后处理模块
        if enable_postprocessor:
            self.postprocessor = NeuralRoadPostProcessor(
                num_classes=num_classes,
                num_iterations=num_iterations,
                hidden_channels=hidden_channels,
                num_heads=num_heads,
                use_morphology=use_morphology,
                soft_threshold_temperature=soft_threshold_temperature,
                morphology_blend_strength=morphology_blend_strength,
                use_direction_bridge=use_direction_bridge,
                bridge_kernel_size=bridge_kernel_size,
                bridge_strength=bridge_strength,
                extra_feature_channels=extra_feature_channels,
            )

    def _adapt_context_feature(
        self,
        feature: Optional[torch.Tensor],
        adapter: Optional[nn.Module],
        reference: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if adapter is None:
            return None

        target_size = reference.shape[2:]
        if feature is None:
            out_channels = adapter[0].out_channels
            return reference.new_zeros((reference.shape[0], out_channels, *target_size))

        if feature.shape[2:] != target_size:
            feature = F.interpolate(
                feature,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
        return adapter(feature)

    def _build_postprocessor_context(
        self, feature_dict: Optional[dict], unet_logits: torch.Tensor
    ) -> Optional[torch.Tensor]:
        if not feature_dict:
            return None

        context_parts = []
        decoder_context = self._adapt_context_feature(
            feature_dict.get("decoder_last_feature"),
            self.decoder_context_adapter,
            unet_logits,
        )
        if decoder_context is not None:
            context_parts.append(decoder_context)

        skip_context = self._adapt_context_feature(
            feature_dict.get("highest_res_skip"),
            self.skip_context_adapter,
            unet_logits,
        )
        if skip_context is not None:
            context_parts.append(skip_context)

        if not context_parts:
            return None
        return torch.cat(context_parts, dim=1)

    def forward(self, x, return_intermediates=False):
        """
        前向传播

        输入:
            x: [B, C, H, W] 原始图像
            return_intermediates: 是否返回中间结果

        输出:
            如果启用后处理:
                refined_logits: [B, num_classes, H, W] 后处理后的分割logits
            如果不启用后处理:
                unet_output: [B, num_classes, H, W] UNet原始输出
        """
        # UNet输出
        backbone_intermediates = {}
        if return_intermediates or self.enable_postprocessor:
            dinounet_output = self.dinounet(x, return_intermediates=True)
            if isinstance(dinounet_output, tuple) and len(dinounet_output) == 2:
                unet_output, backbone_intermediates = dinounet_output
            else:
                unet_output = dinounet_output
        else:
            unet_output = self.dinounet(x)

        # 处理deep supervision输出
        if isinstance(unet_output, list):
            unet_logits = unet_output[0]  # 取主输出
        else:
            unet_logits = unet_output

        # 如果未启用后处理，直接返回UNet输出
        if not self.enable_postprocessor or not self.postprocessor_active:
            if return_intermediates:
                return (
                    unet_logits,
                    unet_logits,
                    {
                        "unet_logits": unet_logits,
                        "refined_logits": unet_logits,
                        **backbone_intermediates,
                    },
                )
            return unet_logits

        # 后处理
        postprocessor_context = self._build_postprocessor_context(
            backbone_intermediates, unet_logits
        )
        refined_logits = self.postprocessor(
            unet_logits, extra_features=postprocessor_context
        )

        if return_intermediates:
            # 返回UNet原始输出、后处理输出、以及中间结果
            return refined_logits, unet_logits, {
                'unet_logits': unet_logits,
                'refined_logits': refined_logits,
                'postprocessor_context': postprocessor_context,
                **backbone_intermediates,
            }

        return refined_logits

    def get_loss(self, images, gt_mask, unet_criterion=None,
                 weight_focal=1.0, weight_dice=1.0, weight_boundary=0.5,
                 focal_alpha=None, focal_gamma=2.0):
        """
        计算组合损失 - 使用Focal Loss替代CE Loss

        参数:
            images: [B, C, H, W] 输入图像
            gt_mask: [B, H, W] 或 [B, 1, H, W] 真值标签
            unet_criterion: UNet原始损失函数（可选）
            weight_focal: 后处理Focal损失权重（替代原来的weight_ce）
            weight_dice: 后处理Dice损失权重
            weight_boundary: 后处理边界损失权重
            focal_alpha: Focal Loss的alpha参数（类别权重）
            focal_gamma: Focal Loss的gamma参数（聚焦参数）

        返回:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """
        # 前向传播
        refined_logits, unet_logits, intermediates = self.forward(images, return_intermediates=True)

        # 1. UNet原始损失（如果提供了criterion）
        unet_loss = 0
        if unet_criterion is not None and self.training:
            if gt_mask.dim() == 3:
                gt = gt_mask.squeeze(1).long()
            else:
                gt = gt_mask.squeeze(1).long()

            # 处理deep supervision
            if isinstance(unet_logits, list):
                unet_loss = unet_criterion(unet_logits, gt)
            else:
                unet_loss = unet_criterion(unet_logits, gt)

        # 2. 后处理模块损失 - 使用Focal Loss
        if self.enable_postprocessor and self.postprocessor_active:
            postprocessor_context = intermediates.get("postprocessor_context")
            post_loss, loss_dict = self.postprocessor.get_loss(
                unet_logits, gt_mask,
                extra_features=postprocessor_context,
                use_dice=True,
                use_boundary=True,
                weight_focal=weight_focal,
                weight_dice=weight_dice,
                weight_boundary=weight_boundary,
                focal_alpha=focal_alpha,
                focal_gamma=focal_gamma
            )
        else:
            post_loss = 0
            loss_dict = {'unet': unet_loss.item() if isinstance(unet_loss, torch.Tensor) else unet_loss}

        # 总损失
        total_loss = unet_loss + self.postprocessor_loss_weight * post_loss

        loss_dict['unet'] = unet_loss.item() if isinstance(unet_loss, torch.Tensor) else unet_loss
        loss_dict['postprocessor'] = post_loss.item() if isinstance(post_loss, torch.Tensor) else post_loss
        loss_dict['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss

        return total_loss, loss_dict

    def set_postprocessor_active(self, active: bool) -> None:
        active = bool(active) and bool(self.enable_postprocessor)
        self.postprocessor_active = active
        if hasattr(self, "postprocessor"):
            if active:
                self.postprocessor.train(self.training)
            else:
                self.postprocessor.eval()


DinoUNetWithPostProcessorBase = DinoUNetWithPostProcessor


# ==================== 便捷函数 ====================

def add_postprocessor_to_model(model, num_classes=2, num_iterations=3,
                               hidden_channels=32, num_heads=4, use_morphology=True,
                               soft_threshold_temperature=0.1,
                               morphology_blend_strength=0.35,
                               use_direction_bridge=True,
                               bridge_kernel_size=9,
                               bridge_strength=0.35,
                               loss_weight=0.3):
    """
    为现有的DinoUNet模型添加后处理模块

    参数:
        model: 现有的DinoUNet模型
        num_classes: 类别数量
        num_iterations: 区域生长迭代次数（默认3，降低过度扩展）
        hidden_channels: 隐藏层通道数
        num_heads: 注意力头数
        use_morphology: 是否使用形态学后处理
        loss_weight: 后处理损失权重

    返回:
        DinoUNetWithPostProcessor实例
    """
    return DinoUNetWithPostProcessor(
        dinounet_model=model,
        num_classes=num_classes,
        enable_postprocessor=True,
        num_iterations=num_iterations,
        hidden_channels=hidden_channels,
        num_heads=num_heads,
        use_morphology=use_morphology,
        soft_threshold_temperature=soft_threshold_temperature,
        morphology_blend_strength=morphology_blend_strength,
        use_direction_bridge=use_direction_bridge,
        bridge_kernel_size=bridge_kernel_size,
        bridge_strength=bridge_strength,
        postprocessor_loss_weight=loss_weight
    )


def enable_postprocessor_for_training(model_with_postprocessor, enable=True):
    """
    启用或禁用后处理模块（用于训练时的消融实验）

    参数:
        model_with_postprocessor: DinoUNetWithPostProcessor实例
        enable: 是否启用后处理
    """
    if isinstance(model_with_postprocessor, DinoUNetWithPostProcessor):
        model_with_postprocessor.set_postprocessor_active(enable)
        print(f"后处理模块: {'启用' if enable else '禁用'}")
    else:
        print("警告: 模型不是DinoUNetWithPostProcessor类型")


# ==================== 测试代码 ====================

if __name__ == "__main__":
    print("=" * 60)
    print("DinoUNet后处理模块测试")
    print("=" * 60)

    # 1. 测试后处理模块
    batch_size = 2
    num_classes = 2
    height, width = 512, 512

    print("\n1. 测试NeuralRoadPostProcessor:")
    postprocessor = NeuralRoadPostProcessor(
        num_classes=num_classes,
        num_iterations=5,
        hidden_channels=32,
        num_heads=4,
        use_morphology=True
    )

    # 模拟UNet输出的logits
    logits = torch.randn(batch_size, num_classes, height, width)

    # 前向传播
    refined_logits = postprocessor(logits)

    print(f"   输入logits形状: {logits.shape}")
    print(f"   输出logits形状: {refined_logits.shape}")
    print(f"   输出值范围: [{refined_logits.min():.3f}, {refined_logits.max():.3f}]")

    # 2. 测试损失计算
    print("\n2. 测试损失计算:")
    gt_mask = torch.randint(0, num_classes, (batch_size, 1, height, width))
    loss, loss_dict = postprocessor.get_loss(logits, gt_mask)

    print(f"   总损失: {loss_dict['total']:.4f}")
    print(f"   Focal损失: {loss_dict['focal']:.4f}")
    print(f"   Dice损失: {loss_dict['dice']:.4f}")
    print(f"   边界损失: {loss_dict['boundary']:.4f}")

    # 3. 统计参数量
    total_params = sum(p.numel() for p in postprocessor.parameters())
    trainable_params = sum(p.numel() for p in postprocessor.parameters() if p.requires_grad)

    print(f"\n3. 后处理模块参数统计:")
    print(f"   总参数量: {total_params:,}")
    print(f"   可训练参数: {trainable_params:,}")

    # 4. 测试DinoUNetWithPostProcessor
    print("\n4. 测试组合模型:")
    print("   (需要实际的DinoUNet模型，此处跳过)")

    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
