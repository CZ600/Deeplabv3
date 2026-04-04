import os

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .utils import cvtColor, preprocess_input, resize_image
from .utils_metrics import fast_hist, per_class_iu

matplotlib.use("Agg")


class LossHistory:
    def __init__(self, log_dir, model, input_shape):
        self.log_dir = log_dir
        self.losses = []
        self.val_loss = []

        os.makedirs(self.log_dir)
        self.writer = SummaryWriter(self.log_dir)
        try:
            dummy_input = torch.randn(2, 3, input_shape[0], input_shape[1])
            self.writer.add_graph(model, dummy_input)
        except Exception:
            pass

    def append_loss(
        self,
        epoch,
        loss,
        val_loss,
        f_score=None,
        val_f_score=None,
        lr=None,
        dice=None,
        val_dice=None,
        precision=None,
        val_precision=None,
        recall=None,
        val_recall=None,
    ):
        self.losses.append(loss)
        self.val_loss.append(val_loss)
        self.writer.add_scalars("loss", {"train": loss, "val": val_loss}, epoch)
        if f_score is not None or val_f_score is not None:
            f_score_dict = {}
            if f_score is not None:
                f_score_dict["train"] = f_score
            if val_f_score is not None:
                f_score_dict["val"] = val_f_score
            if f_score_dict:
                self.writer.add_scalars("f_score", f_score_dict, epoch)
        if dice is not None or val_dice is not None:
            dice_dict = {}
            if dice is not None:
                dice_dict["train"] = dice
            if val_dice is not None:
                dice_dict["val"] = val_dice
            if dice_dict:
                self.writer.add_scalars("dice", dice_dict, epoch)
        if precision is not None or val_precision is not None:
            precision_dict = {}
            if precision is not None:
                precision_dict["train"] = precision
            if val_precision is not None:
                precision_dict["val"] = val_precision
            if precision_dict:
                self.writer.add_scalars("precision", precision_dict, epoch)
        if recall is not None or val_recall is not None:
            recall_dict = {}
            if recall is not None:
                recall_dict["train"] = recall
            if val_recall is not None:
                recall_dict["val"] = val_recall
            if recall_dict:
                self.writer.add_scalars("recall", recall_dict, epoch)
        if lr is not None:
            self.writer.add_scalar("lr", lr, epoch)

    def add_scalar(self, name, value, epoch):
        self.writer.add_scalar(name, value, epoch)

    def add_scalars(self, main_tag, tag_scalar_dict, global_step=None, walltime=None):
        self.writer.add_scalars(main_tag, tag_scalar_dict, global_step, walltime)


class EvalCallback:
    def __init__(
        self,
        net,
        input_shape,
        num_classes,
        image_ids,
        dataset_path,
        log_dir,
        cuda,
        miou_out_path=".temp_miou_out",
        eval_flag=True,
        period=1,
        dataset_split="val",
    ):
        super().__init__()

        self.net = net
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.image_ids = [image_id.split()[0] for image_id in image_ids]
        self.dataset_path = dataset_path
        self.log_dir = log_dir
        self.cuda = cuda
        self.miou_out_path = miou_out_path
        self.eval_flag = eval_flag
        self.period = period
        self.dataset_split = dataset_split
        self.mious = [0]
        self.epoches = [0]

    @staticmethod
    def _ensure_label_map(mask):
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        return mask.astype(np.uint8)

    def get_miou_prediction(self, image):
        image = cvtColor(image)
        original_h, original_w = np.array(image).shape[:2]
        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))
        image_data = np.expand_dims(
            np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1)),
            0,
        )

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            pr = self.net(images)[0]
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()
            top = int((self.input_shape[0] - nh) // 2)
            left = int((self.input_shape[1] - nw) // 2)
            pr = pr[top : top + nh, left : left + nw]
            pr = pr.argmax(axis=-1).astype(np.uint8)
            pr = cv2.resize(pr, (original_w, original_h), interpolation=cv2.INTER_NEAREST)

        return pr

    def get_miou_png(self, image):
        return Image.fromarray(self.get_miou_prediction(image))

    def compute_miou_fast(self):
        gt_dir = os.path.join(self.dataset_path, self.dataset_split, "seg")
        hist = np.zeros((self.num_classes, self.num_classes), dtype=np.float64)

        for image_id in tqdm(self.image_ids):
            image_name = image_id.replace("_mask", "_sat")
            if image_name == image_id:
                image_name = image_id.split("_")[0] + "_sat"

            image_path = os.path.join(self.dataset_path, self.dataset_split, "data", image_name + ".jpg")
            gt_path = os.path.join(gt_dir, image_id + ".png")

            image = Image.open(image_path)
            pred = self.get_miou_prediction(image)
            label = self._ensure_label_map(np.array(Image.open(gt_path)))

            if pred.shape != label.shape:
                pred = cv2.resize(pred, (label.shape[1], label.shape[0]), interpolation=cv2.INTER_NEAREST)

            hist += fast_hist(label.flatten(), pred.flatten(), self.num_classes)

        ious = per_class_iu(hist)
        return float(np.nanmean(ious) * 100.0)

    def on_epoch_end(self, epoch, model_eval):
        if epoch % self.period != 0 or not self.eval_flag:
            return None

        self.net = model_eval
        print("Get miou.")
        temp_miou = self.compute_miou_fast()
        self.mious.append(temp_miou)
        self.epoches.append(epoch)
        print("Get miou done.")
        return temp_miou
