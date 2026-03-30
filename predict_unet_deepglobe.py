#!/usr/bin/env python3
"""
UNet prediction script for DeepGlobe road extraction.

Outputs:
1. output/predict: binary masks, white=road, black=background
2. output/prob: probability maps
3. output/visual: side-by-side visualizations
"""

import argparse
import os
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from nets.unet import UNet
from nets.unet_postprocessor import UNetWithPostProcessor
from utils.utils import preprocess_input, resize_image


class UNetPredictor:
    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        confidence_threshold: float = 0.5,
        num_classes: int = 2,
        input_shape: Tuple[int, int] = (512, 512),
        base_c: int = 64,
        bilinear: bool = True,
        tta: bool = False,
    ) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.base_c = base_c
        self.bilinear = bilinear
        self.tta = tta
        self.device = self._resolve_device(device)

        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_model(self):
        checkpoint = torch.load(self.model_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        else:
            state_dict = checkpoint

        clean_state_dict = {}
        for key, value in state_dict.items():
            new_key = key[7:] if key.startswith("module.") else key
            clean_state_dict[new_key] = value

        use_postprocessor = any(key.startswith("postprocessor.") or key.startswith("unet.") for key in clean_state_dict)
        base_model = UNet(
            num_classes=self.num_classes,
            base_c=self.base_c,
            bilinear=self.bilinear,
        )
        model = (
            UNetWithPostProcessor(base_model, num_classes=self.num_classes)
            if use_postprocessor
            else base_model
        )

        model.load_state_dict(clean_state_dict, strict=True)
        return model

    def preprocess_image(self, image_path: str) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int], np.ndarray]:
        image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Unable to read image: {image_path}")

        orig_h, orig_w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized_pil, nw, nh = resize_image(Image.fromarray(image_rgb), (self.input_shape[1], self.input_shape[0]))
        normalized = preprocess_input(np.array(resized_pil, dtype=np.float32))
        tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).float().unsqueeze(0)
        return tensor, (orig_h, orig_w), (nh, nw), image_rgb

    def _predict_prob_map(self, input_tensor: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            if not self.tta:
                logits = self.model(input_tensor)
                if logits.shape[1] >= 2:
                    return torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
                return torch.sigmoid(logits[0, 0]).cpu().numpy()

            # Average predictions over original, hflip, vflip and hvflip.
            transforms = [
                ((), lambda x: x),
                ((3,), lambda x: torch.flip(x, dims=(1,))),
                ((2,), lambda x: torch.flip(x, dims=(0,))),
                ((2, 3), lambda x: torch.flip(x, dims=(0, 1))),
            ]
            prob_maps = []
            for flip_dims, inverse_fn in transforms:
                augmented = torch.flip(input_tensor, dims=flip_dims) if flip_dims else input_tensor
                logits = self.model(augmented)
                if logits.shape[1] >= 2:
                    probs = torch.softmax(logits, dim=1)[0, 1]
                else:
                    probs = torch.sigmoid(logits[0, 0])
                probs = inverse_fn(probs)
                prob_maps.append(probs.cpu().numpy())

            return np.mean(prob_maps, axis=0)

    def predict_single_image(self, image_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        input_tensor, (orig_h, orig_w), (nh, nw), original_image = self.preprocess_image(image_path)
        input_tensor = input_tensor.to(self.device)

        prob_map = self._predict_prob_map(input_tensor)

        top = int((self.input_shape[0] - nh) // 2)
        left = int((self.input_shape[1] - nw) // 2)
        prob_map = prob_map[top : top + nh, left : left + nw]
        prob_map = cv2.resize(prob_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        prob_map = np.clip(prob_map, 0.0, 1.0)
        prob_map_uint8 = (prob_map * 255.0).astype(np.uint8)
        binary_map = (prob_map >= self.confidence_threshold).astype(np.uint8) * 255
        return prob_map_uint8, binary_map, prob_map, original_image

    @staticmethod
    def load_mask(mask_path: str) -> Optional[np.ndarray]:
        if not os.path.exists(mask_path):
            return None
        mask = np.array(Image.open(mask_path))
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mask_binary = (mask > 128).astype(np.uint8) * 255
        return cv2.cvtColor(mask_binary, cv2.COLOR_GRAY2RGB)

    @staticmethod
    def create_visualization(
        original_image: np.ndarray,
        prob_map: np.ndarray,
        binary_map: np.ndarray,
        mask_image: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        tile_size = (512, 512)
        original_tile = cv2.resize(original_image, tile_size, interpolation=cv2.INTER_LINEAR)
        prob_tile = cv2.applyColorMap(
            cv2.resize(prob_map, tile_size, interpolation=cv2.INTER_LINEAR),
            cv2.COLORMAP_JET,
        )
        prob_tile = cv2.cvtColor(prob_tile, cv2.COLOR_BGR2RGB)
        binary_tile = cv2.cvtColor(
            cv2.resize(binary_map, tile_size, interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2RGB,
        )
        overlay_tile = cv2.addWeighted(original_tile, 0.45, prob_tile, 0.55, 0.0)

        images = [original_tile, prob_tile, binary_tile, overlay_tile]
        titles = ["Original", "Probability", "Binary", "Overlay"]

        if mask_image is not None:
            images.append(cv2.resize(mask_image, tile_size, interpolation=cv2.INTER_NEAREST))
            titles.append("Ground Truth")

        spacing = 20
        header_h = 40
        canvas_h = tile_size[1] + header_h
        canvas_w = len(images) * tile_size[0] + (len(images) - 1) * spacing
        canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

        for index, (image, title) in enumerate(zip(images, titles)):
            x0 = index * (tile_size[0] + spacing)
            canvas[header_h:, x0 : x0 + tile_size[0]] = image
            cv2.putText(
                canvas,
                title,
                (x0 + 16, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        return canvas

    def predict_batch(
        self,
        input_dir: str,
        output_dir: str,
        mask_dir: Optional[str] = None,
        create_visuals: bool = True,
    ) -> None:
        predict_dir = os.path.join(output_dir, "predict")
        prob_dir = os.path.join(output_dir, "prob")
        visual_dir = os.path.join(output_dir, "visual")

        os.makedirs(predict_dir, exist_ok=True)
        os.makedirs(prob_dir, exist_ok=True)
        if create_visuals:
            os.makedirs(visual_dir, exist_ok=True)

        image_files = sorted(name for name in os.listdir(input_dir) if name.endswith("_sat.jpg"))
        print(f"Found {len(image_files)} test images.")

        for index, image_file in enumerate(tqdm(image_files, desc="Predicting")):
            image_path = os.path.join(input_dir, image_file)
            base_name = image_file.replace("_sat.jpg", "")
            prob_map_uint8, binary_map, _, original_image = self.predict_single_image(image_path)

            cv2.imwrite(os.path.join(prob_dir, f"{base_name}_prob.png"), prob_map_uint8)
            cv2.imwrite(os.path.join(predict_dir, f"{base_name}_pred.png"), binary_map)

            if create_visuals:
                mask_image = None
                if mask_dir:
                    mask_image = self.load_mask(os.path.join(mask_dir, f"{base_name}_mask.png"))
                visual = self.create_visualization(original_image, prob_map_uint8, binary_map, mask_image)
                visual_bgr = cv2.cvtColor(visual, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(visual_dir, f"{base_name}_visual.png"), visual_bgr)

            if (index + 1) % 100 == 0:
                print(f"Processed {index + 1}/{len(image_files)} images.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UNet DeepGlobe prediction script")
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.path.join(PROJECT_ROOT, "checkpoints_unet", "best_epoch_weights.pth"),
        help="Path to UNet checkpoint",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe\test\data",
        help="Directory with test images",
    )
    parser.add_argument(
        "--mask_dir",
        type=str,
        default=r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe\test\seg",
        help="Directory with test masks for visualization/evaluation",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "output"),
        help="Output directory",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto/cpu/cuda")
    parser.add_argument("--confidence_threshold", type=float, default=0.3, help="Road threshold")
    parser.add_argument("--base_c", type=int, default=64, help="UNet base channels")
    parser.add_argument("--bilinear", action="store_true", default=True, help="Use bilinear upsampling")
    parser.add_argument("--tta", action="store_true", help="Enable test-time augmentation with flips")
    parser.add_argument(
        "--input_shape",
        type=int,
        nargs=2,
        default=[512, 512],
        help="Inference size as height width",
    )
    parser.add_argument("--no_visual", action="store_true", help="Skip visual output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Starting UNet DeepGlobe prediction")
    print(f"Model: {args.model_path}")
    print(f"Input: {args.input_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Device: {args.device}")
    print(f"Input shape: {tuple(args.input_shape)}")
    print(f"Threshold: {args.confidence_threshold}")
    print(f"TTA: {args.tta}")

    predictor = UNetPredictor(
        model_path=args.model_path,
        device=args.device,
        confidence_threshold=args.confidence_threshold,
        num_classes=2,
        input_shape=tuple(args.input_shape),
        base_c=args.base_c,
        bilinear=args.bilinear,
        tta=args.tta,
    )

    start_time = time.time()
    predictor.predict_batch(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        mask_dir=args.mask_dir,
        create_visuals=not args.no_visual,
    )
    print(f"Prediction completed in {time.time() - start_time:.2f}s.")


if __name__ == "__main__":
    main()
