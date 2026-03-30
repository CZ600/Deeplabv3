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
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import DeeplabDataset, deeplab_dataset_collate
from utils.utils import download_weights, seed_everything, show_config, worker_init_fn
from utils.utils_fit import fit_one_epoch


def load_split_ids(root_path, split_name):
    seg_dir = os.path.join(root_path, split_name, "seg")
    if not os.path.isdir(seg_dir):
        raise FileNotFoundError(f"Split folder not found: {seg_dir}")
    ids = [
        os.path.splitext(name)[0]
        for name in os.listdir(seg_dir)
        if name.lower().endswith(".png")
    ]
    ids.sort()
    return ids


if __name__ == "__main__":
    # Defaults requested by user
    dataset_path = "/root/autodl-fs/dataset"
    logs_dir = "/root/tf-logs/logs"
    save_dir = "/root/tf-logs/checkpoints"
    total_epochs = 100
    save_period = 5
    eval_period = 1

    # Training basics
    Cuda = torch.cuda.is_available()
    seed = 22
    fp16 = True
    num_classes = 2
    backbone = "mobilenet"
    downsample_factor = 16
    input_shape = [1024, 1024]
    pretrained = False
    model_path = "/root/autodl-tmp/DeeplabV3/model_data/deeplab_mobilenetv2.pth"

    # Optimizer settings
    optimizer_type = "sgd"
    momentum = 0.9
    weight_decay = 1e-4
    Init_lr = 7e-3
    Min_lr = Init_lr * 0.01
    lr_decay_type = "cos"

    # Batch and loss settings
    batch_size = 6
    num_workers = 4
    dice_loss = False
    focal_loss = False
    cls_weights = np.ones([num_classes], np.float32)

    seed_everything(seed)
    device = torch.device("cuda" if Cuda else "cpu")

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    if pretrained:
        download_weights(backbone)

    model = DeepLab(num_classes=num_classes, backbone=backbone, downsample_factor=downsample_factor, pretrained=pretrained)
    if not pretrained:
        weights_init(model)

    if model_path:
        print(f"Load weights {model_path}.")
        model_dict = model.state_dict()
        pretrained_dict = torch.load(model_path, map_location=device)
        load_key, no_load_key, temp_dict = [], [], {}
        for k, v in pretrained_dict.items():
            if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                temp_dict[k] = v
                load_key.append(k)
            else:
                no_load_key.append(k)
        model_dict.update(temp_dict)
        model.load_state_dict(model_dict, strict=False)
        print("Successful Load Key:", str(load_key)[:500], "...")
        print("Fail To Load Key:", str(no_load_key)[:500], "...")

    time_str = datetime.datetime.strftime(datetime.datetime.now(), "%Y_%m_%d_%H_%M_%S")
    log_dir = os.path.join(logs_dir, "loss_" + time_str)
    loss_history = LossHistory(log_dir, model, input_shape=input_shape)

    if fp16:
        from torch.cuda.amp import GradScaler as GradScaler

        scaler = GradScaler()
    else:
        scaler = None

    model_train = model.train()
    if Cuda:
        model_train = torch.nn.DataParallel(model)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    train_lines = load_split_ids(dataset_path, "train")
    val_lines = load_split_ids(dataset_path, "val")
    num_train = len(train_lines)
    num_val = len(val_lines)

    show_config(
        num_classes=num_classes,
        backbone=backbone,
        model_path=model_path,
        input_shape=input_shape,
        Init_Epoch=0,
        Freeze_Epoch=0,
        UnFreeze_Epoch=total_epochs,
        Freeze_batch_size=batch_size,
        Unfreeze_batch_size=batch_size,
        Freeze_Train=False,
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
        Cuda,
        eval_flag=True,
        period=eval_period,
        dataset_split="val",
    )

    nbs = 16
    lr_limit_max = 5e-4 if optimizer_type == "adam" else 1e-1
    lr_limit_min = 3e-4 if optimizer_type == "adam" else 5e-4
    if backbone == "xception":
        lr_limit_max = 1e-4 if optimizer_type == "adam" else 1e-1
        lr_limit_min = 1e-4 if optimizer_type == "adam" else 5e-4
    Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
    Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

    optimizer = {
        "adam": optim.Adam(model.parameters(), Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay),
        "sgd": optim.SGD(model.parameters(), Init_lr_fit, momentum=momentum, nesterov=True, weight_decay=weight_decay),
    }[optimizer_type]

    lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, total_epochs)

    for epoch in range(0, total_epochs):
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
            total_epochs,
            Cuda,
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
