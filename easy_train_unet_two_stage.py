#!/usr/bin/env python3
"""
Two-stage training for UNet(ResNet50) with DINO PostProcessor on DeepGlobe.

Stage 1 (epoch 0 ~ freeze_epochs-1): Train UNet only, postprocessor frozen & disabled.
Stage 2 (epoch freeze_epochs ~ total): UNet + PostProcessor joint training (both unfrozen).

Usage:
    python easy_train_unet_two_stage.py
"""

import datetime
import os
import sys
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader

from nets.unet import UNet
from nets.unet_dino_postprocessor import UNetWithDinoPostProcessor
from nets.deeplabv3_training import get_lr_scheduler, set_optimizer_lr, weights_init
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import DeeplabDataset, deeplab_dataset_collate
from utils.utils import seed_everything, show_config, worker_init_fn
from utils.utils_fit import fit_one_epoch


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


def freeze_postprocessor(model):
    count = 0
    if hasattr(model, "postprocessor"):
        for p in model.postprocessor.parameters():
            p.requires_grad = False
            count += p.numel()
    if (
        hasattr(model, "bottleneck_context_adapter")
        and model.bottleneck_context_adapter is not None
    ):
        for p in model.bottleneck_context_adapter.parameters():
            p.requires_grad = False
            count += p.numel()
    if (
        hasattr(model, "decoder_context_adapter")
        and model.decoder_context_adapter is not None
    ):
        for p in model.decoder_context_adapter.parameters():
            p.requires_grad = False
            count += p.numel()
    print(f"Frozen postprocessor + context: {count:,} params")


def unfreeze_postprocessor(model):
    count = 0
    if hasattr(model, "postprocessor"):
        for p in model.postprocessor.parameters():
            p.requires_grad = True
            count += p.numel()
    if (
        hasattr(model, "bottleneck_context_adapter")
        and model.bottleneck_context_adapter is not None
    ):
        for p in model.bottleneck_context_adapter.parameters():
            p.requires_grad = True
            count += p.numel()
    if (
        hasattr(model, "decoder_context_adapter")
        and model.decoder_context_adapter is not None
    ):
        for p in model.decoder_context_adapter.parameters():
            p.requires_grad = True
            count += p.numel()
    print(f"Unfrozen postprocessor + context: {count:,} params")


def freeze_unet(model):
    count = 0
    for p in model.unet.parameters():
        p.requires_grad = False
        count += p.numel()
    print(f"Frozen UNet (ResNet50): {count:,} params")


def count_trainable(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")
    return trainable


if __name__ == "__main__":
    dataset_path = r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe"
    logs_dir = "./logs_unet_two_stage"
    save_dir = "./checkpoints_unet_two_stage"

    seed = 42
    fp16 = True
    num_classes = 2
    input_shape = [512, 512]

    base_c = 64
    bilinear = True
    pretrained = True

    total_epochs = 100
    freeze_epochs = 60
    save_period = 5
    eval_period = 1

    batch_size = 4
    num_workers = 4

    optimizer_type = "adam"
    momentum = 0.9
    weight_decay = 1e-4
    Init_lr = 1e-3
    Min_lr = 1e-5
    lr_decay_type = "cos"

    dice_loss = True
    focal_loss = True
    cls_weights = np.array([1.0, 3.0], np.float32)

    post_loss_weight = 0.3
    post_iterations = 3
    post_hidden_channels = 32
    post_num_heads = 4
    disable_post_morphology = False
    disable_direction_bridge = True
    disable_post_context = False

    seed_everything(seed)

    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    if cuda:
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        print(
            f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
        )

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    print("\nLoading DeepGlobe dataset...")
    train_lines = load_split_ids_deepglobe(dataset_path, "train")
    val_lines = load_split_ids_deepglobe(dataset_path, "val")
    num_train, num_val = len(train_lines), len(val_lines)
    if num_train == 0 or num_val == 0:
        raise ValueError("Dataset is empty.")
    print(f"Training: {num_train}, Validation: {num_val}")

    print(f"\nBuilding UNet with ResNet50 backbone (base_c={base_c})...")
    base_model = UNet(
        num_classes=num_classes,
        base_c=base_c,
        bilinear=bilinear,
        pretrained=pretrained,
    )

    model = UNetWithDinoPostProcessor(
        base_model,
        num_classes=num_classes,
        enable_postprocessor=True,
        postprocessor_loss_weight=post_loss_weight,
        num_iterations=post_iterations,
        hidden_channels=post_hidden_channels,
        num_heads=post_num_heads,
        use_morphology=not disable_post_morphology,
        soft_threshold_temperature=0.1,
        morphology_blend_strength=0.35,
        use_direction_bridge=not disable_direction_bridge,
        bridge_kernel_size=9,
        bridge_strength=0.35,
        use_context_features=not disable_post_context,
    )

    time_str = datetime.datetime.strftime(datetime.datetime.now(), "%Y_%m_%d_%H_%M_%S")
    log_dir = os.path.join(logs_dir, "two_stage_" + time_str)
    loss_history = LossHistory(log_dir, model, input_shape=input_shape)

    if fp16 and cuda:
        from torch.cuda.amp import GradScaler

        scaler = GradScaler()
        print("FP16 mixed precision enabled")
    else:
        scaler = None

    epoch_step = num_train // batch_size
    epoch_step_val = num_val // batch_size
    if epoch_step == 0 or epoch_step_val == 0:
        raise ValueError(
            f"Dataset too small. train={num_train}, val={num_val}, bs={batch_size}"
        )

    train_dataset = DeeplabDataset(
        train_lines, input_shape, num_classes, True, dataset_path, split="train"
    )
    val_dataset = DeeplabDataset(
        val_lines, input_shape, num_classes, False, dataset_path, split="val"
    )

    gen = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=seed),
    )
    gen_val = DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=seed),
    )

    eval_callback = EvalCallback(
        model,
        input_shape,
        num_classes,
        val_lines,
        dataset_path,
        log_dir,
        cuda,
        eval_flag=True,
        period=eval_period,
        dataset_split="val",
    )

    nbs = 16
    lr_limit_max = 1e-3 if optimizer_type == "adam" else 1e-1
    lr_limit_min = 5e-5 if optimizer_type == "adam" else 5e-4
    init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
    min_lr_fit = min(
        max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2
    )

    # ==================== STAGE 1 ====================
    print("\n" + "=" * 60)
    print("STAGE 1: Train UNet only (postprocessor frozen & disabled)")
    print(f"  Epoch 1 ~ {freeze_epochs}")
    print("=" * 60)
    freeze_postprocessor(model)
    model.set_postprocessor_active(False)
    count_trainable(model)

    model_train = model.train()
    if cuda:
        model_train = torch.nn.DataParallel(model)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    optimizer = {
        "adam": optim.Adam(
            model.parameters(),
            init_lr_fit,
            betas=(momentum, 0.999),
            weight_decay=weight_decay,
        ),
        "sgd": optim.SGD(
            model.parameters(),
            init_lr_fit,
            momentum=momentum,
            nesterov=True,
            weight_decay=weight_decay,
        ),
    }[optimizer_type]
    lr_scheduler_func = get_lr_scheduler(
        lr_decay_type, init_lr_fit, min_lr_fit, total_epochs
    )

    show_config(
        num_classes=num_classes,
        backbone="unet_resnet50",
        postprocessor="dino (stage1=off, stage2=on)",
        model_path="ImageNet pretrained ResNet50" if pretrained else "random init",
        input_shape=input_shape,
        Init_Epoch=0,
        Freeze_Epoch=freeze_epochs,
        UnFreeze_Epoch=total_epochs,
        Freeze_batch_size=batch_size,
        Unfreeze_batch_size=batch_size,
        Freeze_Train=True,
        Init_lr=Init_lr,
        Min_lr=Min_lr,
        optimizer_type=optimizer_type,
        momentum=momentum,
        lr_decay_type=lr_decay_type,
        save_period=save_period,
        save_dir=save_dir,
        num_workers=num_workers,
        num_train=num_train,
        num_val=num_val,
    )
    print(f"Stage 1 (UNet only):       epoch 1 ~ {freeze_epochs}")
    print(f"Stage 2 (Joint):            epoch {freeze_epochs + 1} ~ {total_epochs}")
    print(f"Focal: {focal_loss}, Dice: {dice_loss}, Weights: {cls_weights}")
    print(f"Post loss weight: {post_loss_weight}")
    print(f"FP16: {fp16 and cuda}")
    print("=" * 60 + "\n")

    for epoch in range(0, total_epochs):
        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)

        if epoch == freeze_epochs:
            # ==================== STAGE 2 ====================
            print("\n" + "=" * 60)
            print("STAGE 2: Joint training UNet + PostProcessor")
            print(f"  Epoch {freeze_epochs + 1} ~ {total_epochs}")
            print("=" * 60)

            unfreeze_postprocessor(model)
            for p in model.unet.parameters():
                p.requires_grad = True
            model.set_postprocessor_active(True)
            count_trainable(model)

            model_train = model.train()
            if cuda:
                model_train = torch.nn.DataParallel(model)
                cudnn.benchmark = True
                model_train = model_train.cuda()

            eval_callback.net = model

            optimizer = {
                "adam": optim.Adam(
                    model.parameters(),
                    init_lr_fit,
                    betas=(momentum, 0.999),
                    weight_decay=weight_decay,
                ),
                "sgd": optim.SGD(
                    model.parameters(),
                    init_lr_fit,
                    momentum=momentum,
                    nesterov=True,
                    weight_decay=weight_decay,
                ),
            }[optimizer_type]
            for pg in optimizer.param_groups:
                pg["lr"] = init_lr_fit
            print(f"Reset optimizer with all params, LR={init_lr_fit:.6f}\n")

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
            total_epochs,
            cuda,
            dice_loss,
            focal_loss,
            cls_weights,
            num_classes,
            fp16 and cuda,
            scaler,
            save_period,
            save_dir,
            local_rank=0,
        )

    print("\n" + "=" * 60)
    print("Two-stage training completed!")
    print("=" * 60)
