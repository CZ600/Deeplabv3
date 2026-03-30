#!/usr/bin/env python3
"""
DeepGlobe road extraction training script for UNet with a lightweight post-processor.
"""

import argparse
import datetime
import os
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader

from nets.deeplabv3_training import get_lr_scheduler, set_optimizer_lr, weights_init
from nets.unet import UNet
from nets.unet_postprocessor import UNetWithPostProcessor
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import DeeplabDataset, deeplab_dataset_collate
from utils.utils import seed_everything, show_config, worker_init_fn
from utils.utils_fit import fit_one_epoch


def load_split_ids_deepglobe(root_path, split_name):
    txt_path = os.path.join(root_path, f"{split_name}.txt")
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"Annotation file not found: {txt_path}")

    ids = []
    with open(txt_path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            mask_name = os.path.basename(parts[1])
            ids.append(os.path.splitext(mask_name)[0])

    ids.sort()
    print(f"Loaded {len(ids)} samples from {txt_path}")
    return ids


def set_encoder_trainable(model, trainable):
    backbone_model = model.unet if hasattr(model, "unet") else model
    for module_name in ["in_conv", "down1", "down2", "down3", "down4"]:
        module = getattr(backbone_model, module_name, None)
        if module is None:
            continue
        for param in module.parameters():
            param.requires_grad = bool(trainable)


def load_model_weights(model, model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))

    clean_state_dict = {}
    for key, value in checkpoint.items():
        clean_key = key[7:] if key.startswith("module.") else key
        clean_state_dict[clean_key] = value

    model_dict = model.state_dict()
    temp_dict = {}
    load_key = []
    no_load_key = []

    for key, value in clean_state_dict.items():
        direct_match = key in model_dict and np.shape(model_dict[key]) == np.shape(value)
        prefixed_key = f"unet.{key}"
        prefixed_match = prefixed_key in model_dict and np.shape(model_dict[prefixed_key]) == np.shape(value)

        if direct_match:
            temp_dict[key] = value
            load_key.append(key)
        elif prefixed_match:
            temp_dict[prefixed_key] = value
            load_key.append(prefixed_key)
        else:
            no_load_key.append(key)

    model_dict.update(temp_dict)
    model.load_state_dict(model_dict, strict=False)
    print(f"Loaded {len(load_key)} layers from checkpoint, skipped {len(no_load_key)} layers")


def parse_args():
    parser = argparse.ArgumentParser(description="DeepGlobe road extraction training with UNet post-processor")

    parser.add_argument(
        "--dataset-path",
        type=str,
        default=r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe",
        help="DeepGlobe dataset root path",
    )
    parser.add_argument("--logs-dir", type=str, default="./logs_unet", help="Directory to save tensorboard logs")
    parser.add_argument("--save-dir", type=str, default="./checkpoints_unet", help="Directory to save checkpoints")
    parser.add_argument("--model-path", type=str, default="", help="Resume checkpoint or plain UNet weights")

    parser.add_argument("--epochs", type=int, default=80, help="Total training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--input-shape", type=int, nargs=2, default=[512, 512], help="Input shape h w")

    parser.add_argument("--base-c", type=int, default=64, help="UNet base channels")
    parser.add_argument("--bilinear", dest="bilinear", action="store_true", help="Use bilinear upsampling")
    parser.add_argument("--no-bilinear", dest="bilinear", action="store_false", help="Use transposed conv upsampling")
    parser.set_defaults(bilinear=True)

    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adam"], help="Optimizer type")
    parser.add_argument("--lr", type=float, default=0.007, help="Initial learning rate")
    parser.add_argument("--min-lr", type=float, default=7e-5, help="Minimum learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="Optimizer momentum")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--lr-decay-type", type=str, default="cos", choices=["cos", "step"], help="LR schedule")

    parser.add_argument("--focal-loss", dest="focal_loss", action="store_true", help="Enable focal loss")
    parser.add_argument("--no-focal-loss", dest="focal_loss", action="store_false", help="Disable focal loss")
    parser.set_defaults(focal_loss=True)
    parser.add_argument("--dice-loss", dest="dice_loss", action="store_true", help="Enable dice loss")
    parser.add_argument("--no-dice-loss", dest="dice_loss", action="store_false", help="Disable dice loss")
    parser.set_defaults(dice_loss=True)
    parser.add_argument("--cls-weights", dest="cls_weights", action="store_true", help="Use class weights")
    parser.add_argument("--no-cls-weights", dest="cls_weights", action="store_false", help="Disable class weights")
    parser.set_defaults(cls_weights=True)

    parser.add_argument("--freeze-encoder", dest="freeze_encoder", action="store_true", help="Freeze encoder first")
    parser.add_argument("--no-freeze-encoder", dest="freeze_encoder", action="store_false", help="Train all layers")
    parser.set_defaults(freeze_encoder=False)
    parser.add_argument("--freeze-epochs", type=int, default=0, help="Number of frozen epochs")

    parser.add_argument("--fp16", dest="fp16", action="store_true", help="Enable mixed precision")
    parser.add_argument("--no-fp16", dest="fp16", action="store_false", help="Disable mixed precision")
    parser.set_defaults(fp16=True)

    parser.add_argument("--save-period", type=int, default=5, help="Checkpoint save interval")
    parser.add_argument("--eval-period", type=int, default=1, help="Evaluation interval")
    parser.add_argument("--num-classes", type=int, default=2, help="Number of classes including background")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    parser.add_argument("--post-hidden-channels", type=int, default=32, help="Post-processor hidden channels")
    parser.add_argument("--post-iterations", type=int, default=3, help="Region growing iterations")
    parser.add_argument(
        "--aux-loss-weight",
        type=float,
        default=0.4,
        help="Auxiliary raw-logits loss weight",
    )
    parser.add_argument(
        "--soft-threshold-temperature",
        type=float,
        default=0.1,
        help="Soft threshold temperature for initial mask generation",
    )
    parser.add_argument(
        "--morphology-blend-strength",
        type=float,
        default=0.35,
        help="Blend strength for differentiable morphology",
    )
    parser.add_argument(
        "--residual-scale",
        type=float,
        default=1.0,
        help="Scale for logits residual refinement",
    )
    parser.add_argument(
        "--use-postprocessor",
        dest="use_postprocessor",
        action="store_true",
        help="Enable post-processor module",
    )
    parser.add_argument(
        "--no-postprocessor",
        dest="use_postprocessor",
        action="store_false",
        help="Disable post-processor and train plain UNet",
    )
    parser.set_defaults(use_postprocessor=True)
    parser.add_argument(
        "--use-morphology",
        dest="use_morphology",
        action="store_true",
        help="Enable differentiable morphology",
    )
    parser.add_argument(
        "--no-morphology",
        dest="use_morphology",
        action="store_false",
        help="Disable differentiable morphology",
    )
    parser.set_defaults(use_morphology=True)

    return parser.parse_args()


def main():
    args = parse_args()

    seed_everything(args.seed)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")

    if cuda:
        props = torch.cuda.get_device_properties(0)
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {props.total_memory / (1024 ** 3):.2f} GB")

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)

    print("\nLoading DeepGlobe dataset...")
    train_lines = load_split_ids_deepglobe(args.dataset_path, "train")
    val_lines = load_split_ids_deepglobe(args.dataset_path, "val")
    num_train = len(train_lines)
    num_val = len(val_lines)
    if num_train == 0 or num_val == 0:
        raise ValueError("Dataset is empty. Please check train.txt and val.txt.")

    print(f"Training samples: {num_train}")
    print(f"Validation samples: {num_val}")

    sample_img_path = os.path.join(
        args.dataset_path,
        "train",
        "data",
        train_lines[0].replace("_mask", "_sat") + ".jpg",
    )
    if os.path.exists(sample_img_path):
        with Image.open(sample_img_path) as img:
            width, height = img.size
            print(f"Original image size: {height}x{width}")
            print(f"Training input size: {args.input_shape[0]}x{args.input_shape[1]}")

    base_unet = UNet(num_classes=args.num_classes, base_c=args.base_c, bilinear=args.bilinear)
    if not args.model_path:
        weights_init(base_unet)

    if args.use_postprocessor:
        model = UNetWithPostProcessor(
            base_unet,
            num_classes=args.num_classes,
            post_hidden_channels=args.post_hidden_channels,
            post_iterations=args.post_iterations,
            post_use_morphology=args.use_morphology,
            soft_threshold_temperature=args.soft_threshold_temperature,
            morphology_blend_strength=args.morphology_blend_strength,
            residual_scale=args.residual_scale,
            auxiliary_loss_weight=args.aux_loss_weight,
        )
    else:
        model = base_unet

    if args.model_path:
        if not os.path.exists(args.model_path):
            raise FileNotFoundError(f"Checkpoint not found: {args.model_path}")
        print(f"Loading weights from {args.model_path}")
        load_model_weights(model, args.model_path, device)

    if args.freeze_encoder and args.freeze_epochs > 0:
        print("Freezing encoder layers for initial stage")
        set_encoder_trainable(model, trainable=False)

    time_str = datetime.datetime.strftime(datetime.datetime.now(), "%Y_%m_%d_%H_%M_%S")
    log_dir = os.path.join(args.logs_dir, "loss_" + time_str)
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
        raise ValueError(
            f"Dataset is too small for batch_size={batch_size}. train={num_train}, val={num_val}"
        )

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

    gen = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=cuda,
        drop_last=True,
        collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=args.seed),
    )
    gen_val = DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=cuda,
        drop_last=True,
        collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=args.seed),
    )

    eval_callback = EvalCallback(
        model,
        args.input_shape,
        args.num_classes,
        val_lines,
        args.dataset_path,
        log_dir,
        cuda,
        eval_flag=True,
        period=args.eval_period,
        dataset_split="val",
    )

    nbs = 16
    lr_limit_max = 5e-4 if args.optimizer == "adam" else 1e-1
    lr_limit_min = 3e-4 if args.optimizer == "adam" else 5e-4
    init_lr_fit = min(max(batch_size / nbs * args.lr, lr_limit_min), lr_limit_max)
    min_lr_fit = min(max(batch_size / nbs * args.min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

    optimizer = {
        "adam": optim.Adam(
            model.parameters(),
            init_lr_fit,
            betas=(args.momentum, 0.999),
            weight_decay=args.weight_decay,
        ),
        "sgd": optim.SGD(
            model.parameters(),
            init_lr_fit,
            momentum=args.momentum,
            nesterov=True,
            weight_decay=args.weight_decay,
        ),
    }[args.optimizer]
    lr_scheduler_func = get_lr_scheduler(args.lr_decay_type, init_lr_fit, min_lr_fit, args.epochs)

    if args.focal_loss or args.cls_weights:
        cls_weights = np.array([1.0, 3.0], np.float32)
    else:
        cls_weights = np.ones([args.num_classes], np.float32)

    print("\n" + "=" * 60)
    print("DeepGlobe UNet Training Configuration")
    print("=" * 60)
    show_config(
        num_classes=args.num_classes,
        backbone="UNet+PostProcessor" if args.use_postprocessor else "UNet",
        model_path=args.model_path if args.model_path else "None",
        input_shape=args.input_shape,
        Init_Epoch=0,
        Freeze_Epoch=args.freeze_epochs,
        UnFreeze_Epoch=args.epochs,
        Freeze_batch_size=batch_size,
        Unfreeze_batch_size=batch_size,
        Freeze_Train=args.freeze_encoder,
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
    print(f"Base channels: {args.base_c}")
    print(f"Bilinear upsampling: {args.bilinear}")
    print(f"FP16 mixed precision: {args.fp16 and cuda}")
    print(f"Focal loss: {args.focal_loss}")
    print(f"Dice loss: {args.dice_loss}")
    print(f"Class weights: {cls_weights}")
    print(f"Use post-processor: {args.use_postprocessor}")
    if args.use_postprocessor:
        print(f"Post hidden channels: {args.post_hidden_channels}")
        print(f"Post iterations: {args.post_iterations}")
        print(f"Use morphology: {args.use_morphology}")
        print(f"Aux loss weight: {args.aux_loss_weight}")
        print(f"Residual scale: {args.residual_scale}")
    print("=" * 60 + "\n")

    for epoch in range(args.epochs):
        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)

        if args.freeze_encoder and args.freeze_epochs > 0 and epoch == args.freeze_epochs:
            print("Unfreezing encoder layers")
            set_encoder_trainable(model, trainable=True)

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
            cuda,
            args.dice_loss,
            args.focal_loss,
            cls_weights,
            args.num_classes,
            args.fp16 and cuda,
            scaler,
            args.save_period,
            args.save_dir,
            local_rank=0,
        )

    print("\n" + "=" * 60)
    print("Training completed")
    print("=" * 60)


if __name__ == "__main__":
    main()
