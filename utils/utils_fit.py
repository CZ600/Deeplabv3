import os

import torch
from nets.deeplabv3_training import CE_Loss, Dice_loss, Focal_Loss
from nets.unet_postprocessor import compute_joint_unet_post_loss
from tqdm import tqdm

from utils.utils import get_lr
from utils.utils_metrics import f_score, precision_recall


def _compute_loss_from_outputs(
    outputs,
    pngs,
    labels,
    weights,
    num_classes,
    focal_loss,
    dice_loss,
    auxiliary_loss_weight,
):
    if isinstance(outputs, dict):
        loss, metric_outputs, loss_stats = compute_joint_unet_post_loss(
            outputs,
            pngs,
            labels,
            weights,
            num_classes,
            focal_loss=focal_loss,
            dice_loss=dice_loss,
            auxiliary_loss_weight=auxiliary_loss_weight,
        )
        return loss, metric_outputs, loss_stats

    if focal_loss:
        loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
    else:
        loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)

    if dice_loss:
        loss = loss + Dice_loss(outputs, labels)

    return loss, outputs, {}


def _build_segmentation_criterion(
    weights,
    num_classes,
    focal_loss,
    dice_loss,
    labels,
):
    def criterion(outputs, pngs):
        if focal_loss:
            loss = Focal_Loss(outputs, pngs, weights, num_classes=num_classes)
        else:
            loss = CE_Loss(outputs, pngs, weights, num_classes=num_classes)
        if dice_loss:
            loss = loss + Dice_loss(outputs, labels)
        return loss

    return criterion


def _compute_model_custom_loss(
    model_train,
    model_instance,
    imgs,
    pngs,
    labels,
    weights,
    num_classes,
    focal_loss,
    dice_loss,
):
    seg_criterion = _build_segmentation_criterion(
        weights=weights,
        num_classes=num_classes,
        focal_loss=focal_loss,
        dice_loss=dice_loss,
        labels=labels,
    )
    outputs = model_train(imgs, return_aux=True)
    loss, metric_outputs, loss_stats = model_instance.compute_loss_from_outputs(
        model_outputs=outputs,
        gt_mask=pngs,
        seg_criterion=seg_criterion,
    )
    return loss, metric_outputs, loss_stats


def fit_one_epoch(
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
    Epoch,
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
):
    total_loss = 0
    total_refined_loss = 0
    total_aux_loss = 0
    total_f_score = 0
    total_precision = 0
    total_recall = 0

    val_loss = 0
    val_refined_loss = 0
    val_aux_loss = 0
    val_f_score = 0
    val_precision = 0
    val_recall = 0

    base_model = model_train.module if hasattr(model_train, "module") else model_train
    supports_aux_output = getattr(base_model, "supports_aux_output", False)
    supports_custom_loss = getattr(base_model, "supports_custom_loss", False)
    auxiliary_loss_weight = getattr(base_model, "auxiliary_loss_weight", 0.0)

    if local_rank == 0:
        print("Start Train")
        pbar = tqdm(total=epoch_step, desc=f"Epoch {epoch + 1}/{Epoch}", postfix=dict, mininterval=0.3)

    model_train.train()
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step:
            break
        imgs, pngs, labels = batch

        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs = imgs.cuda(local_rank)
                pngs = pngs.cuda(local_rank)
                labels = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)

        optimizer.zero_grad()

        if not fp16:
            if supports_custom_loss:
                loss, metric_outputs, loss_stats = _compute_model_custom_loss(
                    model_train,
                    base_model,
                    imgs,
                    pngs,
                    labels,
                    weights,
                    num_classes,
                    focal_loss,
                    dice_loss,
                )
            else:
                outputs = model_train(imgs, return_aux=True) if supports_aux_output else model_train(imgs)
                loss, metric_outputs, loss_stats = _compute_loss_from_outputs(
                    outputs,
                    pngs,
                    labels,
                    weights,
                    num_classes,
                    focal_loss,
                    dice_loss,
                    auxiliary_loss_weight,
                )

            with torch.no_grad():
                _f_score = f_score(metric_outputs, labels)
                _precision, _recall = precision_recall(metric_outputs, labels)

            loss.backward()
            optimizer.step()
        else:
            from torch.cuda.amp import autocast

            with autocast():
                if supports_custom_loss:
                    loss, metric_outputs, loss_stats = _compute_model_custom_loss(
                        model_train,
                        base_model,
                        imgs,
                        pngs,
                        labels,
                        weights,
                        num_classes,
                        focal_loss,
                        dice_loss,
                    )
                else:
                    outputs = model_train(imgs, return_aux=True) if supports_aux_output else model_train(imgs)
                    loss, metric_outputs, loss_stats = _compute_loss_from_outputs(
                        outputs,
                        pngs,
                        labels,
                        weights,
                        num_classes,
                        focal_loss,
                        dice_loss,
                        auxiliary_loss_weight,
                    )

                with torch.no_grad():
                    _f_score = f_score(metric_outputs, labels)
                    _precision, _recall = precision_recall(metric_outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss.item()
        total_refined_loss += loss_stats.get("refined_loss", loss.item())
        total_aux_loss += loss_stats.get("aux_loss", 0.0)
        total_f_score += _f_score.item()
        total_precision += _precision.item()
        total_recall += _recall.item()

        if local_rank == 0:
            global_step = epoch * epoch_step + iteration + 1
            loss_history.add_scalar("step/loss", loss.item(), global_step)
            loss_history.add_scalar("step/f_score", _f_score.item(), global_step)
            loss_history.add_scalar("step/precision", _precision.item(), global_step)
            loss_history.add_scalar("step/recall", _recall.item(), global_step)
            loss_history.add_scalar("step/lr", get_lr(optimizer), global_step)
            if loss_stats:
                loss_history.add_scalar("step/refined_loss", loss_stats.get("refined_loss", loss.item()), global_step)
                loss_history.add_scalar("step/aux_loss", loss_stats.get("aux_loss", 0.0), global_step)
            pbar.set_postfix(
                **{
                    "total_loss": total_loss / (iteration + 1),
                    "f_score": total_f_score / (iteration + 1),
                    "lr": get_lr(optimizer),
                }
            )
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print("Finish Train")
        print("Start Validation")
        pbar = tqdm(total=epoch_step_val, desc=f"Epoch {epoch + 1}/{Epoch}", postfix=dict, mininterval=0.3)

    model_train.eval()
    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        imgs, pngs, labels = batch
        with torch.no_grad():
            weights = torch.from_numpy(cls_weights)
            if cuda:
                imgs = imgs.cuda(local_rank)
                pngs = pngs.cuda(local_rank)
                labels = labels.cuda(local_rank)
                weights = weights.cuda(local_rank)

            if supports_custom_loss:
                loss, metric_outputs, loss_stats = _compute_model_custom_loss(
                    model_train,
                    base_model,
                    imgs,
                    pngs,
                    labels,
                    weights,
                    num_classes,
                    focal_loss,
                    dice_loss,
                )
            else:
                outputs = model_train(imgs, return_aux=True) if supports_aux_output else model_train(imgs)
                loss, metric_outputs, loss_stats = _compute_loss_from_outputs(
                    outputs,
                    pngs,
                    labels,
                    weights,
                    num_classes,
                    focal_loss,
                    dice_loss,
                    auxiliary_loss_weight,
                )

            _f_score = f_score(metric_outputs, labels)
            _precision, _recall = precision_recall(metric_outputs, labels)

            val_loss += loss.item()
            val_refined_loss += loss_stats.get("refined_loss", loss.item())
            val_aux_loss += loss_stats.get("aux_loss", 0.0)
            val_f_score += _f_score.item()
            val_precision += _precision.item()
            val_recall += _recall.item()

            if local_rank == 0:
                global_step = epoch * epoch_step_val + iteration + 1
                loss_history.add_scalar("step/val_loss", loss.item(), global_step)
                loss_history.add_scalar("step/val_f_score", _f_score.item(), global_step)
                loss_history.add_scalar("step/val_precision", _precision.item(), global_step)
                loss_history.add_scalar("step/val_recall", _recall.item(), global_step)
                if loss_stats:
                    loss_history.add_scalar(
                        "step/val_refined_loss", loss_stats.get("refined_loss", loss.item()), global_step
                    )
                    loss_history.add_scalar("step/val_aux_loss", loss_stats.get("aux_loss", 0.0), global_step)
                pbar.set_postfix(
                    **{
                        "val_loss": val_loss / (iteration + 1),
                        "f_score": val_f_score / (iteration + 1),
                        "lr": get_lr(optimizer),
                    }
                )
                pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print("Finish Validation")

        avg_loss = total_loss / epoch_step
        avg_val_loss = val_loss / epoch_step_val
        avg_f_score = total_f_score / epoch_step
        avg_val_f_score = val_f_score / epoch_step_val
        avg_precision = total_precision / epoch_step
        avg_val_precision = val_precision / epoch_step_val
        avg_recall = total_recall / epoch_step
        avg_val_recall = val_recall / epoch_step_val
        current_lr = get_lr(optimizer)

        loss_history.append_loss(
            epoch + 1,
            avg_loss,
            avg_val_loss,
            f_score=avg_f_score,
            val_f_score=avg_val_f_score,
            dice=avg_f_score,
            val_dice=avg_val_f_score,
            precision=avg_precision,
            val_precision=avg_val_precision,
            recall=avg_recall,
            val_recall=avg_val_recall,
            lr=current_lr,
        )

        if supports_aux_output:
            loss_history.add_scalar("epoch/refined_loss", total_refined_loss / epoch_step, epoch + 1)
            loss_history.add_scalar("epoch/aux_loss", total_aux_loss / epoch_step, epoch + 1)
            loss_history.add_scalar("epoch/val_refined_loss", val_refined_loss / epoch_step_val, epoch + 1)
            loss_history.add_scalar("epoch/val_aux_loss", val_aux_loss / epoch_step_val, epoch + 1)

        miou = eval_callback.on_epoch_end(epoch + 1, model_train)
        if miou is not None:
            loss_history.add_scalar("miou", miou, epoch + 1)

        print("Epoch:" + str(epoch + 1) + "/" + str(Epoch))
        print("Total Loss: %.3f || Val Loss: %.3f " % (avg_loss, avg_val_loss))

        if (epoch + 1) % save_period == 0 or epoch + 1 == Epoch:
            torch.save(
                model.state_dict(),
                os.path.join(save_dir, "ep%03d-loss%.3f-val_loss%.3f.pth" % (epoch + 1, avg_loss, avg_val_loss)),
            )

        if len(loss_history.val_loss) <= 1 or avg_val_loss <= min(loss_history.val_loss):
            print("Save best model to best_epoch_weights.pth")
            torch.save(model.state_dict(), os.path.join(save_dir, "best_epoch_weights.pth"))

        torch.save(model.state_dict(), os.path.join(save_dir, "last_epoch_weights.pth"))
