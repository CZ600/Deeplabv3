#!/usr/bin/env python3
"""
Simple DeepLabV3+ training script for DeepGlobe with a lightweight post-processor.
"""

import datetime
import os
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader

from nets.deeplabv3_plus import DeepLab
from nets.deeplabv3_training import get_lr_scheduler, set_optimizer_lr, weights_init
from nets.unet_postprocessor import DeepLabWithPostProcessor
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import DeeplabDataset, deeplab_dataset_collate
from utils.utils import seed_everything, show_config, worker_init_fn
from utils.utils_fit import fit_one_epoch


def load_split_ids(root_path, split_name):
    txt_path = os.path.join(root_path, f"{split_name}.txt")
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"Annotation file not found: {txt_path}")

    ids = []
    with open(txt_path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) >= 2:
                mask_name = os.path.basename(parts[1])
                ids.append(os.path.splitext(mask_name)[0])
    ids.sort()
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
        direct_ok = key in model_dict and model_dict[key].shape == value.shape
        prefixed_key = f"base_model.{key}"
        prefixed_ok = prefixed_key in model_dict and model_dict[prefixed_key].shape == value.shape
        if direct_ok:
            matched[key] = value
        elif prefixed_ok:
            matched[prefixed_key] = value

    model_dict.update(matched)
    model.load_state_dict(model_dict, strict=False)
    print(f"Loaded {len(matched)} compatible tensors from {model_path}")


def set_backbone_trainable(model, trainable):
    backbone_holder = model.deeplab if hasattr(model, "deeplab") else model
    for param in backbone_holder.backbone.parameters():
        param.requires_grad = bool(trainable)


if __name__ == "__main__":
    dataset_path = r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe"
    logs_dir = "./logs_deeplab_post"
    save_dir = "./checkpoints_deeplab_post"
    total_epochs = 80
    save_period = 5
    eval_period = 10

    cuda = torch.cuda.is_available()
    seed = 42
    fp16 = cuda
    num_classes = 2
    backbone = "mobilenet"
    downsample_factor = 16
    input_shape = [512, 512]
    pretrained = False
    model_path = ""

    optimizer_type = "sgd"
    momentum = 0.9
    weight_decay = 1e-4
    init_lr = 7e-3
    min_lr = init_lr * 0.01
    lr_decay_type = "cos"

    batch_size = 8
    num_workers = 4
    dice_loss = True
    focal_loss = True
    cls_weights = np.array([1.0, 3.0], np.float32)

    freeze_backbone = False
    freeze_epochs = 0

    seed_everything(seed)
    device = torch.device("cuda" if cuda else "cpu")

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    base_model = DeepLab(
        num_classes=num_classes,
        backbone=backbone,
        downsample_factor=downsample_factor,
        pretrained=pretrained,
    )
    if not pretrained and not model_path:
        weights_init(base_model)

    model = DeepLabWithPostProcessor(
        base_model,
        num_classes=num_classes,
        post_hidden_channels=32,
        post_iterations=3,
        post_use_morphology=True,
        soft_threshold_temperature=0.1,
        morphology_blend_strength=0.35,
        residual_scale=1.0,
        auxiliary_loss_weight=0.4,
    )

    if model_path:
        load_model_weights(model, model_path, device)

    if freeze_backbone and freeze_epochs > 0:
        set_backbone_trainable(model, False)

    time_str = datetime.datetime.strftime(datetime.datetime.now(), "%Y_%m_%d_%H_%M_%S")
    log_dir = os.path.join(logs_dir, "loss_" + time_str)
    loss_history = LossHistory(log_dir, model, input_shape=input_shape)

    scaler = torch.cuda.amp.GradScaler() if fp16 else None

    model_train = model.train()
    if cuda:
        model_train = torch.nn.DataParallel(model)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    train_lines = load_split_ids(dataset_path, "train")
    val_lines = load_split_ids(dataset_path, "val")
    num_train = len(train_lines)
    num_val = len(val_lines)

    show_config(
        num_classes=num_classes,
        backbone=f"{backbone}+post",
        model_path=model_path if model_path else "None",
        input_shape=input_shape,
        Init_Epoch=0,
        Freeze_Epoch=freeze_epochs,
        UnFreeze_Epoch=total_epochs,
        Freeze_batch_size=batch_size,
        Unfreeze_batch_size=batch_size,
        Freeze_Train=freeze_backbone,
        Init_lr=init_lr,
        Min_lr=min_lr,
        optimizer_type=optimizer_type,
        momentum=momentum,
        lr_decay_type=lr_decay_type,
        save_period=save_period,
        save_dir=save_dir,
        num_workers=num_workers,
        num_train=num_train,
        num_val=num_val,
    )

    epoch_step = num_train // batch_size
    epoch_step_val = num_val // batch_size
    if epoch_step == 0 or epoch_step_val == 0:
        raise ValueError("Dataset is too small for the current batch_size.")

    train_dataset = DeeplabDataset(train_lines, input_shape, num_classes, True, dataset_path, split="train")
    val_dataset = DeeplabDataset(val_lines, input_shape, num_classes, False, dataset_path, split="val")

    gen = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=cuda,
        drop_last=True,
        collate_fn=deeplab_dataset_collate,
        worker_init_fn=partial(worker_init_fn, rank=0, seed=seed),
    )
    gen_val = DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=cuda,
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
    lr_limit_max = 1e-1 if optimizer_type == "sgd" else 5e-4
    lr_limit_min = 5e-4 if optimizer_type == "sgd" else 3e-4
    init_lr_fit = min(max(batch_size / nbs * init_lr, lr_limit_min), lr_limit_max)
    min_lr_fit = min(max(batch_size / nbs * min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

    optimizer = {
        "adam": optim.Adam(model.parameters(), init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay),
        "sgd": optim.SGD(model.parameters(), init_lr_fit, momentum=momentum, nesterov=True, weight_decay=weight_decay),
    }[optimizer_type]

    lr_scheduler_func = get_lr_scheduler(lr_decay_type, init_lr_fit, min_lr_fit, total_epochs)

    for epoch in range(total_epochs):
        set_optimizer_lr(optimizer, lr_scheduler_func, epoch)
        if freeze_backbone and freeze_epochs > 0 and epoch == freeze_epochs:
            set_backbone_trainable(model, True)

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
            fp16,
            scaler,
            save_period,
            save_dir,
            local_rank=0,
        )
