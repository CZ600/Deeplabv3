#!/usr/bin/env python3
"""
后处理模块单独训练脚本
基于预训练的DeepLab模型，只训练DINO后处理模块
"""

import datetime
import os
import sys
import argparse
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from nets.deeplabv3_plus import DeepLab
from nets.deeplab_dino_postprocessor import DeepLabWithDinoPostProcessor
from nets.deeplabv3_training import get_lr_scheduler, set_optimizer_lr, weights_init
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import DeeplabDataset, deeplab_dataset_collate
from utils.utils import download_weights, seed_everything, show_config, worker_init_fn
from utils.utils_fit import fit_one_epoch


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


def freeze_deeplab_only_train_postprocessor(model):
    """
    冻结整个DeepLab模型，只训练后处理模块
    """
    print("\n" + "=" * 60)
    print("冻结DeepLab模型，只训练后处理模块")
    print("=" * 60)

    # 1. 冻结整个deeplab部分
    deeplab_params = 0
    for param in model.deeplab.parameters():
        param.requires_grad = False
        deeplab_params += param.numel()
    print(f"  冻结 DeepLab 参数: {deeplab_params:,}")

    # 2. 确保后处理模块可训练
    post_params = 0
    if hasattr(model, "postprocessor"):
        for param in model.postprocessor.parameters():
            param.requires_grad = True
            post_params += param.numel()
    print(f"  可训练 后处理 参数: {post_params:,}")

    # 3. 确保context适配器也可训练
    context_params = 0
    if (
        hasattr(model, "aspp_context_adapter")
        and model.aspp_context_adapter is not None
    ):
        for param in model.aspp_context_adapter.parameters():
            param.requires_grad = True
            context_params += param.numel()
    if (
        hasattr(model, "decoder_context_adapter")
        and model.decoder_context_adapter is not None
    ):
        for param in model.decoder_context_adapter.parameters():
            param.requires_grad = True
            context_params += param.numel()
    if context_params > 0:
        print(f"  可训练 Context适配器 参数: {context_params:,}")

    total_trainable = post_params + context_params
    print(f"\n  总可训练参数: {total_trainable:,}")
    print("=" * 60 + "\n")


def load_checkpoint_state_dict(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint.get(
            "model_state_dict", checkpoint.get("state_dict", checkpoint)
        )
    clean_state_dict = {}
    for key, value in checkpoint.items():
        clean_key = key[7:] if key.startswith("module.") else key
        clean_state_dict[clean_key] = value
    return clean_state_dict


def load_deeplab_weights(model, model_path, device):
    """
    专门加载DeepLab权重（不包含后处理模块）
    """
    pretrained_dict = load_checkpoint_state_dict(model_path, device)
    model_dict = model.state_dict()
    matched_dict = {}

    for key, value in pretrained_dict.items():
        candidate_keys = [key]
        if not key.startswith("deeplab."):
            candidate_keys.append(f"deeplab.{key}")

        for candidate_key in candidate_keys:
            if candidate_key in model_dict and np.shape(
                model_dict[candidate_key]
            ) == np.shape(value):
                matched_dict[candidate_key] = value
                break

    model_dict.update(matched_dict)
    model.load_state_dict(model_dict, strict=False)
    print(f"Loaded {len(matched_dict)} DeepLab tensors from {model_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Postprocessor Only Training - DeepGlobe Road Extraction"
    )

    # 数据集路径
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe",
        help="DeepGlobe dataset root path",
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default="./logs_postprocessor_only",
        help="Directory to save training logs",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./checkpoints_postprocessor_only",
        help="Directory to save model checkpoints",
    )

    # 预训练DeepLab权重
    parser.add_argument(
        "--deeplab-weights",
        type=str,
        default="./checkpoints_deepglobe/best_epoch_weights.pth",
        help="Path to pretrained DeepLab weights",
    )

    # 训练基础配置
    parser.add_argument("--epochs", type=int, default=40, help="Total training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size per GPU")
    parser.add_argument(
        "--num-workers", type=int, default=4, help="Number of data loading workers"
    )
    parser.add_argument(
        "--input-shape",
        type=int,
        nargs=2,
        default=[512, 512],
        help="Input image size (height width)",
    )

    # 模型配置 - 固定使用resnet50
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        choices=["mobilenet", "xception", "resnet50"],
        help="Backbone network (should match pretrained weights)",
    )
    parser.add_argument(
        "--downsample-factor",
        type=int,
        default=16,
        choices=[8, 16],
        help="Downsample factor",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=2,
        help="Number of classes (including background)",
    )

    # 后处理模块配置 - 禁用注意力和方向桥接
    parser.add_argument(
        "--post-loss-weight",
        type=float,
        default=0.3,
        help="Loss weight applied to the postprocessor branch",
    )
    parser.add_argument(
        "--post-iterations",
        type=int,
        default=3,
        help="Number of iterative postprocessor updates",
    )
    parser.add_argument(
        "--post-hidden-channels",
        type=int,
        default=32,
        help="Hidden channels used by the postprocessor",
    )
    parser.add_argument(
        "--post-num-heads",
        type=int,
        default=4,
        help="Compatibility argument (not used in v1)",
    )

    # 禁用的模块
    parser.add_argument(
        "--disable-post-morphology",
        action="store_true",
        default=False,
        help="Disable morphology refinement",
    )
    parser.add_argument(
        "--disable-direction-bridge",
        action="store_true",
        default=True,
        help="Disable direction-aware connectivity bridge (DISABLED by default)",
    )
    parser.add_argument(
        "--disable-post-context",
        action="store_true",
        default=False,
        help="Disable DeepLab feature context",
    )

    # 优化器配置
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adam",
        choices=["sgd", "adam"],
        help="Optimizer type (Adam recommended for postprocessor)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Initial learning rate (higher for postprocessor only)",
    )
    parser.add_argument(
        "--min-lr", type=float, default=1e-5, help="Minimum learning rate"
    )
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument(
        "--lr-decay-type",
        type=str,
        default="cos",
        choices=["cos", "step"],
        help="Learning rate decay type",
    )

    # 损失函数配置 - 使用默认后处理损失
    parser.add_argument(
        "--focal-loss",
        action="store_true",
        default=True,
        help="Use focal loss (default for postprocessor)",
    )
    parser.add_argument(
        "--focal-alpha", type=float, default=0.25, help="Focal loss alpha"
    )
    parser.add_argument(
        "--focal-gamma", type=float, default=2.0, help="Focal loss gamma"
    )
    parser.add_argument(
        "--dice-loss",
        action="store_true",
        default=True,
        help="Use dice loss (default for postprocessor)",
    )
    parser.add_argument(
        "--cls-weights",
        action="store_true",
        default=True,
        help="Use class weights (default for postprocessor)",
    )

    # 其他配置
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--fp16", action="store_true", help="Use mixed precision training"
    )
    parser.add_argument(
        "--save-period", type=int, default=5, help="Save checkpoint every N epochs"
    )
    parser.add_argument(
        "--eval-period", type=int, default=1, help="Evaluate every N epochs"
    )

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    # 设置随机种子
    seed_everything(args.seed)

    # 检查 CUDA
    Cuda = torch.cuda.is_available()
    device = torch.device("cuda" if Cuda else "cpu")

    if Cuda:
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        print(
            f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
        )

    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)

    # 加载数据集
    print("\nLoading DeepGlobe dataset...")
    train_lines = load_split_ids_deepglobe(args.dataset_path, "train")
    val_lines = load_split_ids_deepglobe(args.dataset_path, "val")

    num_train = len(train_lines)
    num_val = len(val_lines)

    if num_train == 0 or num_val == 0:
        raise ValueError("Dataset is empty. Please check dataset path.")

    print(f"Training samples: {num_train}")
    print(f"Validation samples: {num_val}")

    # 创建模型
    print(f"\nBuilding DeepLabV3+ with {args.backbone} backbone...")
    base_model = DeepLab(
        num_classes=args.num_classes,
        backbone=args.backbone,
        downsample_factor=args.downsample_factor,
        pretrained=False,
    )

    # 创建带后处理的模型 - 禁用注意力和方向桥接
    print(
        "Building DeepLab with DINO PostProcessor (attention and direction bridge DISABLED)..."
    )
    model = DeepLabWithDinoPostProcessor(
        base_model,
        num_classes=args.num_classes,
        enable_postprocessor=True,
        postprocessor_loss_weight=args.post_loss_weight,
        num_iterations=args.post_iterations,
        hidden_channels=args.post_hidden_channels,
        num_heads=args.post_num_heads,
        use_morphology=not args.disable_post_morphology,
        soft_threshold_temperature=0.1,
        morphology_blend_strength=0.35,
        use_direction_bridge=not args.disable_direction_bridge,
        bridge_kernel_size=9,
        bridge_strength=0.35,
        use_context_features=not args.disable_post_context,
    )

    # 加载预训练DeepLab权重
    if args.deeplab_weights and os.path.exists(args.deeplab_weights):
        print(f"Loading pretrained DeepLab weights from {args.deeplab_weights}")
        load_deeplab_weights(model, args.deeplab_weights, device)
    else:
        raise FileNotFoundError(f"DeepLab weights not found: {args.deeplab_weights}")

    # 冻结DeepLab，只训练后处理模块
    freeze_deeplab_only_train_postprocessor(model)

    # 记录训练日志
    time_str = datetime.datetime.strftime(datetime.datetime.now(), "%Y_%m_%d_%H_%M_%S")
    log_dir = os.path.join(args.logs_dir, "Post_" + time_str)
    loss_history = LossHistory(log_dir, model, input_shape=args.input_shape)

    # 混合精度训练
    if args.fp16:
        from torch.cuda.amp import GradScaler

        scaler = GradScaler()
        print("Using mixed precision training (FP16)")
    else:
        scaler = None

    # 准备模型训练
    model_train = model.train()
    if Cuda:
        model_train = torch.nn.DataParallel(model)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    # 计算训练步数
    batch_size = args.batch_size
    epoch_step = num_train // batch_size
    epoch_step_val = num_val // batch_size

    if epoch_step == 0 or epoch_step_val == 0:
        raise ValueError("Dataset is too small for the current batch size.")

    # 创建数据集
    train_dataset = DeeplabDataset(
        train_lines,
        args.input_shape,
        args.num_classes,
        train=True,
        dataset_path=args.dataset_path,
        split="train",
    )

    val_dataset = DeeplabDataset(
        val_lines,
        args.input_shape,
        args.num_classes,
        train=False,
        dataset_path=args.dataset_path,
        split="val",
    )

    # 创建数据加载器
    gen = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=args.seed),
    )

    gen_val = DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=args.seed),
    )

    # 评估回调
    eval_callback = EvalCallback(
        model,
        args.input_shape,
        args.num_classes,
        val_lines,
        args.dataset_path,
        log_dir,
        Cuda,
        eval_flag=True,
        period=args.eval_period,
        dataset_split="val",
    )

    # 计算学习率（使用更高的学习率用于后处理）
    nbs = 16
    lr_limit_max = 1e-3 if args.optimizer == "adam" else 1e-2
    lr_limit_min = 5e-5 if args.optimizer == "adam" else 1e-4

    Init_lr_fit = min(max(batch_size / nbs * args.lr, lr_limit_min), lr_limit_max)
    Min_lr_fit = min(
        max(batch_size / nbs * args.min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2
    )

    # 创建优化器 - 只优化requires_grad=True的参数
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"\nOptimizing {len(trainable_params)} parameter groups")

    optimizer = {
        "adam": optim.Adam(
            trainable_params,
            Init_lr_fit,
            betas=(args.momentum, 0.999),
            weight_decay=args.weight_decay,
        ),
        "sgd": optim.SGD(
            trainable_params,
            Init_lr_fit,
            momentum=args.momentum,
            nesterov=True,
            weight_decay=args.weight_decay,
        ),
    }[args.optimizer]

    # 学习率调度器
    lr_scheduler_func = get_lr_scheduler(
        args.lr_decay_type, Init_lr_fit, Min_lr_fit, args.epochs
    )

    # 类别权重
    if args.focal_loss or args.cls_weights:
        cls_weights = np.array([1.0, 3.0], np.float32)
    else:
        cls_weights = np.ones([args.num_classes], np.float32)

    # 打印训练配置
    print("\n" + "=" * 60)
    print("Postprocessor Only Training Configuration")
    print("=" * 60)
    show_config(
        num_classes=args.num_classes,
        backbone=args.backbone,
        postprocessor="dino (attention & direction bridge DISABLED)",
        deeplab_weights=args.deeplab_weights,
        input_shape=args.input_shape,
        Init_Epoch=0,
        Freeze_Epoch=0,
        UnFreeze_Epoch=args.epochs,
        Freeze_batch_size=batch_size,
        Unfreeze_batch_size=batch_size,
        Freeze_Train=False,
        Init_lr=args.lr,
        Min_lr=args.min_lr,
        optimizer_type=args.optimizer,
        momentum=args.momentum,
        lr_decay_type=args.lr_decay_type,
        save_period=args.save_period,
        save_dir=args.save_dir,
        num_workers=args.num_workers,
        num_train=num_train,
        num_val=num_val,
    )
    print("=" * 60)
    print(f"Focal Loss: {args.focal_loss}")
    print(f"Dice Loss: {args.dice_loss}")
    print(f"Class Weights: {cls_weights}")
    print(f"FP16 Mixed Precision: {args.fp16}")
    print(f"TensorBoard: {args.logs_dir}")
    print("=" * 60 + "\n")

    # 训练循环
    for epoch in range(0, args.epochs):
        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)

        fit_one_epoch(
            model_train,
            model,
            loss_history,
            eval_callback,
            optimizer,
            epoch,
            epoch_step,
            epoch_step_val,
            gen,
            gen_val,
            args.epochs,
            Cuda,
            args.dice_loss,
            args.focal_loss,
            cls_weights,
            args.num_classes,
            args.fp16,
            scaler,
            args.save_period,
            args.save_dir,
            local_rank=0,
        )

    print("\n" + "=" * 60)
    print("Postprocessor training completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
