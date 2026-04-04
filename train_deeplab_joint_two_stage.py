#!/usr/bin/env python3
"""
Two-stage training for DeepLabV3+ with DINO PostProcessor on DeepGlobe.

Stage 1 (epoch 1 ~ freeze_epochs):  Train DeepLab only, postprocessor disabled.
Stage 2 (freeze_epochs+1 ~ total):  Train DeepLab + PostProcessor jointly.

References: train_unet_deepglobe.py (freeze/encoder pattern)
            train_deepglobe.py (deeplab loading)
            train_postprocessor_only.py (postprocessor config)
"""

import argparse
import datetime
import os
import sys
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


def load_model_weights(model, model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    clean_state_dict = {}
    for key, value in checkpoint.items():
        clean_key = key[7:] if key.startswith("module.") else key
        clean_state_dict[clean_key] = value
    model_dict = model.state_dict()
    matched = {}
    for key, value in clean_state_dict.items():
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
    return len(matched)


def freeze_postprocessor(model):
    count = 0
    if hasattr(model, "postprocessor"):
        for p in model.postprocessor.parameters():
            p.requires_grad = False
            count += 1
    if hasattr(model, "aspp_context_adapter") and model.aspp_context_adapter is not None:
        for p in model.aspp_context_adapter.parameters():
            p.requires_grad = False
            count += 1
    if hasattr(model, "decoder_context_adapter") and model.decoder_context_adapter is not None:
        for p in model.decoder_context_adapter.parameters():
            p.requires_grad = False
            count += 1
    print(f"Frozen {count} postprocessor param groups")


def unfreeze_postprocessor(model):
    count = 0
    if hasattr(model, "postprocessor"):
        for p in model.postprocessor.parameters():
            p.requires_grad = True
            count += 1
    if hasattr(model, "aspp_context_adapter") and model.aspp_context_adapter is not None:
        for p in model.aspp_context_adapter.parameters():
            p.requires_grad = True
            count += 1
    if hasattr(model, "decoder_context_adapter") and model.decoder_context_adapter is not None:
        for p in model.decoder_context_adapter.parameters():
            p.requires_grad = True
            count += 1
    print(f"Unfrozen {count} postprocessor param groups")


def count_trainable(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
    return trainable


def parse_args():
    parser = argparse.ArgumentParser(description="Two-stage DeepLab+PostProcessor training")

    parser.add_argument("--dataset-path", type=str,
                        default="/root/autodl-fs/Deepglobe/deepglobe")
    parser.add_argument("--logs-dir", type=str,
                        default="/root/tf-logs/logs_joint")
    parser.add_argument("--save-dir", type=str,
                        default="./checkpoint_joint")
    parser.add_argument("--model-path", type=str, default="",
                        help="Optional: resume from checkpoint or load pretrained deeplab weights")

    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--freeze-epochs", type=int, default=40,
                        help="Stage1: train deeplab only for this many epochs; "
                             "Stage2: jointly train deeplab+post for remaining epochs")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--input-shape", type=int, nargs=2, default=[512, 512])

    parser.add_argument("--backbone", type=str, default="resnet50",
                        choices=["mobilenet", "xception", "resnet50"])
    parser.add_argument("--downsample-factor", type=int, default=16, choices=[8, 16])
    parser.add_argument("--num-classes", type=int, default=2)

    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"])
    parser.add_argument("--lr", type=float, default=0.007)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-decay-type", type=str, default="cos", choices=["cos", "step"])

    parser.add_argument("--focal-loss", action="store_true", default=True)
    parser.add_argument("--dice-loss", action="store_true", default=True)
    parser.add_argument("--cls-weights", action="store_true", default=True)

    parser.add_argument("--post-loss-weight", type=float, default=0.3)
    parser.add_argument("--post-iterations", type=int, default=3)
    parser.add_argument("--post-hidden-channels", type=int, default=32)
    parser.add_argument("--post-num-heads", type=int, default=4)
    parser.add_argument("--disable-post-morphology", action="store_true", default=False)
    parser.add_argument("--disable-direction-bridge", action="store_true", default=True)
    parser.add_argument("--disable-post-context", action="store_true", default=False)

    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--save-period", type=int, default=5)
    parser.add_argument("--eval-period", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    if cuda:
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)

    print("\nLoading DeepGlobe dataset...")
    train_lines = load_split_ids_deepglobe(args.dataset_path, "train")
    val_lines = load_split_ids_deepglobe(args.dataset_path, "val")
    num_train, num_val = len(train_lines), len(val_lines)
    if num_train == 0 or num_val == 0:
        raise ValueError("Dataset is empty.")
    print(f"Training: {num_train}, Validation: {num_val}")

    base_model = DeepLab(
        num_classes=args.num_classes,
        backbone=args.backbone,
        downsample_factor=args.downsample_factor,
        pretrained=False,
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

    if args.model_path and os.path.exists(args.model_path):
        print(f"\nLoading weights from {args.model_path}")
        load_model_weights(model, args.model_path, device)
    else:
        print("\nRandom initialization (weights_init)")
        weights_init(base_model)

    print(f"\nfreeze-epochs={args.freeze_epochs}, total-epochs={args.epochs}")

    print("\n" + "=" * 60)
    print("STAGE 1: Train DeepLab only (postprocessor frozen & disabled)")
    print("=" * 60)
    freeze_postprocessor(model)
    model.set_postprocessor_active(False)
    count_trainable(model)

    time_str = datetime.datetime.strftime(datetime.datetime.now(), "%Y_%m_%d_%H_%M_%S")
    log_dir = os.path.join(args.logs_dir, "joint_" + time_str)
    loss_history = LossHistory(log_dir, model, input_shape=args.input_shape)

    scaler = torch.cuda.amp.GradScaler() if args.fp16 and cuda else None

    model_train = model.train()
    if cuda:
        model_train = torch.nn.DataParallel(model)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    batch_size = args.batch_size
    epoch_step = num_train // batch_size
    epoch_step_val = num_val // batch_size
    if epoch_step == 0 or epoch_step_val == 0:
        raise ValueError(f"Dataset too small. train={num_train}, val={num_val}, bs={batch_size}")

    train_dataset = DeeplabDataset(
        train_lines, args.input_shape, args.num_classes,
        train=True, dataset_path=args.dataset_path, split="train")
    val_dataset = DeeplabDataset(
        val_lines, args.input_shape, args.num_classes,
        train=False, dataset_path=args.dataset_path, split="val")

    gen = DataLoader(
        train_dataset, shuffle=True, batch_size=batch_size,
        num_workers=args.num_workers, pin_memory=cuda, drop_last=True,
        collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=args.seed))
    gen_val = DataLoader(
        val_dataset, shuffle=False, batch_size=batch_size,
        num_workers=args.num_workers, pin_memory=cuda, drop_last=True,
        collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=args.seed))

    eval_callback = EvalCallback(
        model, args.input_shape, args.num_classes, val_lines,
        args.dataset_path, log_dir, cuda,
        eval_flag=True, period=args.eval_period, dataset_split="val")

    nbs = 16
    lr_limit_max = 5e-4 if args.optimizer == "adam" else 1e-1
    lr_limit_min = 3e-4 if args.optimizer == "adam" else 5e-4
    init_lr = min(max(batch_size / nbs * args.lr, lr_limit_min), lr_limit_max)
    min_lr = min(max(batch_size / nbs * args.min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

    optimizer = {
        "adam": optim.Adam(model.parameters(), init_lr,
                           betas=(args.momentum, 0.999), weight_decay=args.weight_decay),
        "sgd": optim.SGD(model.parameters(), init_lr,
                         momentum=args.momentum, nesterov=True, weight_decay=args.weight_decay),
    }[args.optimizer]
    lr_scheduler_func = get_lr_scheduler(args.lr_decay_type, init_lr, min_lr, args.epochs)

    if args.focal_loss or args.cls_weights:
        cls_weights = np.array([1.0, 3.0], np.float32)
    else:
        cls_weights = np.ones([args.num_classes], np.float32)

    print("\n" + "=" * 60)
    print("Two-Stage Joint Training Configuration")
    print("=" * 60)
    show_config(
        num_classes=args.num_classes,
        backbone=args.backbone,
        postprocessor="dino (stage1=off, stage2=on)",
        model_path=args.model_path or "random init",
        input_shape=args.input_shape,
        Init_Epoch=0,
        Freeze_Epoch=args.freeze_epochs,
        UnFreeze_Epoch=args.epochs,
        Freeze_batch_size=batch_size,
        Unfreeze_batch_size=batch_size,
        Freeze_Train=True,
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
    print(f"Stage 1 (DeeLab only):     epoch 1 ~ {args.freeze_epochs}")
    stage2_start = args.freeze_epochs + 1
    stage2_end = args.epochs
    print(f"Stage 2 (Joint):            epoch {stage2_start} ~ {stage2_end}")
    print(f"Focal Loss: {args.focal_loss}, Dice Loss: {args.dice_loss}")
    print(f"Class Weights: {cls_weights}")
    print(f"Post loss weight: {args.post_loss_weight}")
    print(f"FP16: {args.fp16 and cuda}")
    print("=" * 60 + "\n")

    for epoch in range(0, args.epochs):
        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)

        if epoch == args.freeze_epochs:
            print("\n" + "=" * 60)
            print("STAGE 2: Joint training (DeepLab + PostProcessor)")
            print("=" * 60)
            unfreeze_postprocessor(model)
            model.set_postprocessor_active(True)
            count_trainable(model)

            model_train = model.train()
            if cuda:
                model_train = torch.nn.DataParallel(model)
                cudnn.benchmark = True
                model_train = model_train.cuda()

            eval_callback.net = model

            for pg in optimizer.param_groups:
                pg["lr"] = init_lr
            print(f"Reset LR to {init_lr:.6f}\n")

        fit_one_epoch(
            model_train, model, loss_history, eval_callback,
            optimizer, epoch, epoch_step, epoch_step_val,
            gen, gen_val, args.epochs, cuda,
            args.dice_loss, args.focal_loss, cls_weights,
            args.num_classes, args.fp16 and cuda, scaler,
            args.save_period, args.save_dir, local_rank=0,
        )

    print("\n" + "=" * 60)
    print("Two-stage training completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
