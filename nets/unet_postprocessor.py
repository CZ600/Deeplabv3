import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.deeplabv3_training import CE_Loss, Dice_loss, Focal_Loss


class AdaptiveThresholdModule(nn.Module):
    def __init__(self, hidden_channels=32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, hidden_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels, 1, 1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)

    def forward(self, prob_map):
        if prob_map.shape[1] > 1:
            foreground_prob = prob_map[:, 1:2, :, :]
        else:
            foreground_prob = prob_map

        x = F.relu(self.bn1(self.conv1(foreground_prob)))
        x = F.relu(self.bn2(self.conv2(x)))
        return torch.sigmoid(self.conv3(x))


class BoundaryAwareModule(nn.Module):
    def __init__(self, out_channels=32):
        super().__init__()
        self.grad_conv3 = nn.Conv2d(1, out_channels, 3, padding=1)
        self.grad_conv5 = nn.Conv2d(1, out_channels, 5, padding=2)
        self.grad_conv7 = nn.Conv2d(1, out_channels, 7, padding=3)
        self.fusion = nn.Conv2d(out_channels * 3, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.boundary_score = nn.Conv2d(out_channels, 1, 1)

    def forward(self, prob_map):
        if prob_map.shape[1] > 1:
            foreground_prob = prob_map[:, 1:2, :, :]
        else:
            foreground_prob = prob_map

        g3 = F.relu(self.grad_conv3(foreground_prob))
        g5 = F.relu(self.grad_conv5(foreground_prob))
        g7 = F.relu(self.grad_conv7(foreground_prob))
        fused = torch.cat([g3, g5, g7], dim=1)
        fused = F.relu(self.bn(self.fusion(fused)))
        return torch.sigmoid(self.boundary_score(fused))


class RegionGrowingIterationModule(nn.Module):
    def __init__(self, hidden_channels=32):
        super().__init__()
        self.conv1 = nn.Conv2d(3, hidden_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.update_conv = nn.Conv2d(hidden_channels, 1, 1)
        self.gate_conv = nn.Conv2d(hidden_channels, 1, 1)

    def forward(self, current_mask, foreground_prob, boundary_map):
        x = torch.cat([current_mask, foreground_prob, boundary_map], dim=1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        update = torch.sigmoid(self.update_conv(x))
        gate = torch.sigmoid(self.gate_conv(x))
        updated_mask = current_mask + gate * update * (1.0 - boundary_map)
        return torch.clamp(updated_mask, 0.0, 1.0)


class MorphologicalModule(nn.Module):
    def __init__(self, kernel_size=5, blend_strength=0.35):
        super().__init__()
        self.kernel_size = kernel_size
        self.blend_strength = blend_strength
        self.dilation_conv = nn.Conv2d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.erosion_conv = nn.Conv2d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self._init_kernels()

    def _init_kernels(self):
        kernel = torch.zeros(1, 1, self.kernel_size, self.kernel_size)
        center = self.kernel_size // 2
        for y in range(self.kernel_size):
            for x in range(self.kernel_size):
                if (x - center) ** 2 + (y - center) ** 2 <= center ** 2:
                    kernel[0, 0, y, x] = 1.0
        kernel = kernel / kernel.sum().clamp(min=1.0)
        with torch.no_grad():
            self.dilation_conv.weight.copy_(kernel)
            self.erosion_conv.weight.copy_(kernel)

    def forward(self, mask):
        dilated = torch.sigmoid(self.dilation_conv(mask) * 3.0)
        eroded = torch.sigmoid(self.erosion_conv(dilated) * 3.0 - 1.5)
        strength = float(np.clip(self.blend_strength, 0.0, 1.0))
        return torch.clamp(mask + strength * (eroded - mask), 0.0, 1.0)


class LightweightRoadPostProcessor(nn.Module):
    def __init__(
        self,
        num_classes=2,
        num_iterations=3,
        hidden_channels=32,
        use_morphology=True,
        soft_threshold_temperature=0.1,
        morphology_blend_strength=0.35,
        residual_scale=1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_iterations = max(1, int(num_iterations))
        self.use_morphology = bool(use_morphology)
        self.soft_threshold_temperature = max(float(soft_threshold_temperature), 1e-4)
        self.residual_scale = float(residual_scale)

        self.adaptive_threshold = AdaptiveThresholdModule(hidden_channels=hidden_channels)
        self.boundary_detector = BoundaryAwareModule(out_channels=hidden_channels)
        self.region_growing = RegionGrowingIterationModule(hidden_channels=hidden_channels)

        if self.use_morphology:
            self.morphology = MorphologicalModule(
                kernel_size=5,
                blend_strength=morphology_blend_strength,
            )

        refine_in_channels = num_classes + 3
        self.refine = nn.Sequential(
            nn.Conv2d(refine_in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, num_classes, 1),
        )
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, logits):
        if self.num_classes > 1:
            prob_map = torch.softmax(logits, dim=1)
            foreground_prob = prob_map[:, 1:2, :, :]
        else:
            foreground_prob = torch.sigmoid(logits)
            prob_map = foreground_prob

        threshold_map = self.adaptive_threshold(prob_map)
        current_mask = torch.sigmoid(
            (foreground_prob - threshold_map) / self.soft_threshold_temperature
        )
        boundary_map = self.boundary_detector(prob_map)

        for _ in range(self.num_iterations):
            current_mask = self.region_growing(current_mask, foreground_prob, boundary_map)

        if self.use_morphology:
            current_mask = self.morphology(current_mask)

        refine_input = torch.cat([logits, current_mask, foreground_prob, boundary_map], dim=1)
        delta_logits = self.refine(refine_input)
        return logits + self.residual_scale * delta_logits


class SegmentationModelWithPostProcessor(nn.Module):
    supports_aux_output = True

    def __init__(
        self,
        base_model,
        num_classes=2,
        post_hidden_channels=32,
        post_iterations=3,
        post_use_morphology=True,
        soft_threshold_temperature=0.1,
        morphology_blend_strength=0.35,
        residual_scale=1.0,
        auxiliary_loss_weight=0.4,
    ):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        self.auxiliary_loss_weight = float(auxiliary_loss_weight)
        self.postprocessor = LightweightRoadPostProcessor(
            num_classes=num_classes,
            num_iterations=post_iterations,
            hidden_channels=post_hidden_channels,
            use_morphology=post_use_morphology,
            soft_threshold_temperature=soft_threshold_temperature,
            morphology_blend_strength=morphology_blend_strength,
            residual_scale=residual_scale,
        )

    def forward(self, x, return_aux=False):
        raw_logits = self.base_model(x)
        refined_logits = self.postprocessor(raw_logits)
        if return_aux:
            return {
                "logits": refined_logits,
                "refined_logits": refined_logits,
                "raw_logits": raw_logits,
            }
        return refined_logits


class UNetWithPostProcessor(SegmentationModelWithPostProcessor):
    def __init__(self, unet_model, **kwargs):
        super().__init__(unet_model, **kwargs)
        self.unet = self.base_model


class DeepLabWithPostProcessor(SegmentationModelWithPostProcessor):
    def __init__(self, deeplab_model, **kwargs):
        super().__init__(deeplab_model, **kwargs)
        self.deeplab = self.base_model


def _single_segmentation_loss(outputs, pngs, labels, cls_weights, num_classes, focal_loss, dice_loss):
    if focal_loss:
        loss = Focal_Loss(outputs, pngs, cls_weights, num_classes=num_classes)
    else:
        loss = CE_Loss(outputs, pngs, cls_weights, num_classes=num_classes)

    if dice_loss:
        loss = loss + Dice_loss(outputs, labels)
    return loss


def compute_joint_unet_post_loss(
    model_outputs,
    pngs,
    labels,
    cls_weights,
    num_classes,
    focal_loss=False,
    dice_loss=False,
    auxiliary_loss_weight=0.4,
):
    if not isinstance(model_outputs, dict):
        loss = _single_segmentation_loss(
            model_outputs, pngs, labels, cls_weights, num_classes, focal_loss, dice_loss
        )
        return loss, model_outputs, {}

    refined_logits = model_outputs["logits"]
    raw_logits = model_outputs.get("raw_logits")
    refined_loss = _single_segmentation_loss(
        refined_logits, pngs, labels, cls_weights, num_classes, focal_loss, dice_loss
    )
    total_loss = refined_loss
    stats = {"refined_loss": refined_loss.detach().item()}

    if raw_logits is not None:
        aux_loss = _single_segmentation_loss(
            raw_logits, pngs, labels, cls_weights, num_classes, focal_loss, dice_loss
        )
        total_loss = total_loss + float(auxiliary_loss_weight) * aux_loss
        stats["aux_loss"] = aux_loss.detach().item()
    else:
        stats["aux_loss"] = 0.0

    return total_loss, refined_logits, stats
