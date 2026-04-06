import torch
import torch.nn as nn
import torch.nn.functional as F

from dinounet_postprocessor import NeuralRoadPostProcessor


class UNetWithDinoPostProcessor(nn.Module):
    supports_aux_output = True
    supports_custom_loss = True

    def __init__(
        self,
        unet_model,
        num_classes=2,
        enable_postprocessor=True,
        postprocessor_loss_weight=0.3,
        num_iterations=3,
        hidden_channels=32,
        num_heads=4,
        use_morphology=True,
        soft_threshold_temperature=0.1,
        morphology_blend_strength=0.35,
        use_direction_bridge=True,
        bridge_kernel_size=9,
        bridge_strength=0.35,
        use_context_features=True,
        context_channels_per_source=8,
    ):
        super().__init__()
        self.unet = unet_model
        self.base_model = unet_model
        self.num_classes = num_classes
        self.enable_postprocessor = bool(enable_postprocessor)
        self.postprocessor_active = bool(enable_postprocessor)
        self.postprocessor_loss_weight = float(postprocessor_loss_weight)
        self.auxiliary_loss_weight = 0.0
        self.use_context_features = bool(use_context_features)
        self.context_channels_per_source = int(max(1, context_channels_per_source))

        base_c = getattr(unet_model, "base_c", 64)
        bilinear = getattr(unet_model, "bilinear", True)
        factor = 2 if bilinear else 1

        bottleneck_ch = base_c * 16 // factor
        decoder_out_ch = base_c * 2 // factor

        extra_feature_channels = 0
        self.bottleneck_context_adapter = None
        self.decoder_context_adapter = None
        if self.use_context_features:
            self.bottleneck_context_adapter = nn.Sequential(
                nn.Conv2d(
                    bottleneck_ch,
                    self.context_channels_per_source,
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm2d(self.context_channels_per_source),
                nn.ReLU(inplace=True),
            )
            self.decoder_context_adapter = nn.Sequential(
                nn.Conv2d(
                    decoder_out_ch,
                    self.context_channels_per_source,
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm2d(self.context_channels_per_source),
                nn.ReLU(inplace=True),
            )
            extra_feature_channels = self.context_channels_per_source * 2

        if self.enable_postprocessor:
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

    def _extract_raw_logits_and_context(self, x):
        height, width = x.size(2), x.size(3)

        x0 = self.unet.encoder_stem(x)
        x1 = self.unet.encoder1(x0)
        x2 = self.unet.encoder2(x1)
        x3 = self.unet.encoder3(x2)
        x4 = self.unet.encoder4(x3)

        bn = self.unet.bottleneck(x4)

        d1 = self.unet.up1(bn, self.unet.skip3_proj(x3))
        d2 = self.unet.up2(d1, self.unet.skip2_proj(x2))
        d3 = self.unet.up3(d2, self.unet.skip1_proj(x1))

        raw_logits = self.unet.out_conv(self.unet.up_final(d3))

        context = None
        if self.use_context_features:
            context_parts = [
                F.interpolate(
                    self.bottleneck_context_adapter(bn),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=True,
                ),
                F.interpolate(
                    self.decoder_context_adapter(d3),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=True,
                ),
            ]
            context = torch.cat(context_parts, dim=1)

        return raw_logits, context

    def forward(self, x, return_aux=False):
        raw_logits, context = self._extract_raw_logits_and_context(x)

        if not self.enable_postprocessor or not self.postprocessor_active:
            if return_aux:
                return {
                    "logits": raw_logits,
                    "refined_logits": raw_logits,
                    "raw_logits": raw_logits,
                    "postprocessor_context": context,
                }
            return raw_logits

        refined_logits = self.postprocessor(raw_logits, extra_features=context)
        if return_aux:
            return {
                "logits": refined_logits,
                "refined_logits": refined_logits,
                "raw_logits": raw_logits,
                "postprocessor_context": context,
            }
        return refined_logits

    def get_loss(
        self,
        images,
        gt_mask,
        seg_criterion=None,
        weight_focal=1.0,
        weight_dice=1.0,
        weight_boundary=0.5,
        focal_alpha=None,
        focal_gamma=2.0,
    ):
        model_outputs = self.forward(images, return_aux=True)
        return self.compute_loss_from_outputs(
            model_outputs=model_outputs,
            gt_mask=gt_mask,
            seg_criterion=seg_criterion,
            weight_focal=weight_focal,
            weight_dice=weight_dice,
            weight_boundary=weight_boundary,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
        )

    def compute_loss_from_outputs(
        self,
        model_outputs,
        gt_mask,
        seg_criterion=None,
        weight_focal=1.0,
        weight_dice=1.0,
        weight_boundary=0.5,
        focal_alpha=None,
        focal_gamma=2.0,
    ):
        raw_logits = model_outputs["raw_logits"]
        refined_logits = model_outputs["refined_logits"]
        context = model_outputs.get("postprocessor_context")

        if not self.enable_postprocessor or not self.postprocessor_active:
            if seg_criterion is None:
                raise ValueError(
                    "seg_criterion must be provided when postprocessor is disabled."
                )
            base_loss = seg_criterion(raw_logits, gt_mask)
            return (
                base_loss,
                raw_logits,
                {
                    "refined_loss": base_loss.detach().item(),
                    "aux_loss": 0.0,
                },
            )

        base_loss = 0.0
        if seg_criterion is not None:
            base_loss = seg_criterion(raw_logits, gt_mask)

        post_loss, post_loss_stats = self.postprocessor.get_loss(
            raw_logits,
            gt_mask,
            extra_features=context,
            use_dice=True,
            use_boundary=True,
            weight_focal=weight_focal,
            weight_dice=weight_dice,
            weight_boundary=weight_boundary,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
        )
        total_loss = base_loss + self.postprocessor_loss_weight * post_loss
        stats = {
            "refined_loss": post_loss.detach().item()
            if isinstance(post_loss, torch.Tensor)
            else float(post_loss),
            "aux_loss": base_loss.detach().item()
            if isinstance(base_loss, torch.Tensor)
            else float(base_loss),
            "post_focal_loss": post_loss_stats.get("focal", 0.0),
            "post_dice_loss": post_loss_stats.get("dice", 0.0),
            "post_boundary_loss": post_loss_stats.get("boundary", 0.0),
        }
        return total_loss, refined_logits, stats

    def set_postprocessor_active(self, active):
        active = bool(active) and bool(self.enable_postprocessor)
        self.postprocessor_active = active
        if hasattr(self, "postprocessor"):
            if active:
                self.postprocessor.train(self.training)
            else:
                self.postprocessor.eval()
