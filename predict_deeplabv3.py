#!/usr/bin/env python3
"""
DeepLabV3+ prediction script for DeepGlobe-style road extraction.
"""

import argparse
import os
import sys
import time
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from nets.deeplabv3_plus import DeepLab
from nets.deeplab_dino_postprocessor import DeepLabWithDinoPostProcessor
from utils.utils import preprocess_input, resize_image


class DeepLabV3Predictor:
    def __init__(
        self,
        model_path: str,
        num_classes: int = 2,
        backbone: str = "resnet50",
        input_shape: Tuple[int, int] = (512, 512),
        downsample_factor: int = 16,
        device: str = "auto",
    ):
        self.model_path = model_path
        self.num_classes = num_classes
        self.backbone = backbone
        self.input_shape = input_shape
        self.downsample_factor = downsample_factor
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)

        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

        print(f"Model loaded: {model_path}")
        print(f"Device: {self.device}")
        print(f"Config: backbone={backbone}, input_shape={input_shape}")

    @staticmethod
    def _load_checkpoint_state_dict(model_path, device):
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        clean_state_dict = {}
        for key, value in state_dict.items():
            clean_key = key[7:] if key.startswith("module.") else key
            clean_state_dict[clean_key] = value
        return clean_state_dict

    @staticmethod
    def _load_model_weights(model, clean_state_dict):
        model_dict = model.state_dict()
        matched_dict = {}

        for key, value in clean_state_dict.items():
            candidate_keys = [key]
            if key.startswith("deeplab."):
                candidate_keys.append(key[len("deeplab."):])
            else:
                candidate_keys.append(f"deeplab.{key}")

            for candidate_key in candidate_keys:
                if candidate_key in model_dict and np.shape(model_dict[candidate_key]) == np.shape(value):
                    matched_dict[candidate_key] = value
                    break

        model_dict.update(matched_dict)
        model.load_state_dict(model_dict, strict=False)
        return len(matched_dict)

    def _load_model(self):
        base_model = DeepLab(
            num_classes=self.num_classes,
            backbone=self.backbone,
            downsample_factor=self.downsample_factor,
            pretrained=False,
        )

        clean_state_dict = self._load_checkpoint_state_dict(self.model_path, self.device)

        use_postprocessor = any(
            key.startswith("postprocessor.") or key.startswith("deeplab.")
            for key in clean_state_dict
        )
        model = (
            DeepLabWithDinoPostProcessor(
                base_model,
                num_classes=self.num_classes,
                enable_postprocessor=True,
            )
            if use_postprocessor
            else base_model
        )
        matched_count = self._load_model_weights(model, clean_state_dict)
        print(f"Loaded {matched_count} compatible tensors from checkpoint")
        return model

    def preprocess_image(self, image_path: str) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
        image = Image.open(image_path).convert("RGB")
        orig_w, orig_h = image.size
        image_resized, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))
        image_np = np.array(image_resized, dtype=np.float32)
        image_np = preprocess_input(image_np)
        image_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float().unsqueeze(0)
        return image_tensor, (orig_h, orig_w), (nh, nw)

    def predict_single_image(self, image_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        input_tensor, (orig_h, orig_w), (nh, nw) = self.preprocess_image(image_path)
        input_tensor = input_tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            road_prob = probs[0, 1].cpu().numpy()

        top = int((self.input_shape[0] - nh) // 2)
        left = int((self.input_shape[1] - nw) // 2)
        road_prob = road_prob[top : top + nh, left : left + nw]
        prob_float = cv2.resize(road_prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        prob_map_uint8 = np.clip(prob_float * 255.0, 0, 255).astype(np.uint8)
        binary_map = (prob_map_uint8 > 128).astype(np.uint8) * 255
        return prob_map_uint8, binary_map, prob_float

    def create_visualization(
        self,
        original_image: np.ndarray,
        prob_map: np.ndarray,
        binary_map: np.ndarray,
        mask_image: np.ndarray = None,
    ) -> np.ndarray:
        target_size = (512, 512)

        if len(original_image.shape) == 3:
            original_resized = cv2.resize(original_image, target_size)
        else:
            original_resized = cv2.cvtColor(cv2.resize(original_image, target_size), cv2.COLOR_GRAY2RGB)

        prob_colored = cv2.applyColorMap(cv2.resize(prob_map, target_size), cv2.COLORMAP_JET)
        binary_resized = cv2.resize(binary_map, target_size)
        binary_colored = cv2.cvtColor(binary_resized, cv2.COLOR_GRAY2RGB)
        prob_overlay = cv2.addWeighted(original_resized, 0.4, prob_colored, 0.6, 0)

        if mask_image is not None:
            if len(mask_image.shape) == 3:
                mask_resized = cv2.resize(mask_image, target_size)
            else:
                mask_resized = cv2.cvtColor(cv2.resize(mask_image, target_size), cv2.COLOR_GRAY2RGB)
            images = [original_resized, prob_colored, binary_colored, prob_overlay, mask_resized]
            titles = ["Original", "Probability Map", "Binary Map", "Overlay", "Ground Truth"]
        else:
            images = [original_resized, prob_colored, binary_colored, prob_overlay]
            titles = ["Original", "Probability Map", "Binary Map", "Overlay"]

        h_space = 20
        total_width = len(images) * target_size[0] + (len(images) - 1) * h_space
        total_height = target_size[1] + 60
        result = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255

        for i, (img, title) in enumerate(zip(images, titles)):
            x_offset = i * (target_size[0] + h_space)
            result[40 : 40 + target_size[1], x_offset : x_offset + target_size[0]] = img
            cv2.putText(
                result,
                title,
                (x_offset + 20, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
            )

        return result

    def predict_batch(self, input_dir: str, output_dir: str, mask_dir: str = None, create_visuals: bool = True) -> None:
        predict_dir = os.path.join(output_dir, "predictions")
        visual_dir = os.path.join(output_dir, "visualizations")

        os.makedirs(predict_dir, exist_ok=True)
        if create_visuals:
            os.makedirs(visual_dir, exist_ok=True)

        image_files = [f for f in os.listdir(input_dir) if f.endswith("_sat.jpg")]
        image_files.sort()

        print(f"Found {len(image_files)} test images")

        for i, image_file in enumerate(tqdm(image_files, desc="Predicting")):
            try:
                image_path = os.path.join(input_dir, image_file)
                base_name = image_file.replace("_sat.jpg", "")
                prob_filename = f"{base_name}_prob.png"
                binary_filename = f"{base_name}_pred.png"

                prob_map, binary_map, _ = self.predict_single_image(image_path)
                cv2.imwrite(os.path.join(predict_dir, prob_filename), prob_map)
                cv2.imwrite(os.path.join(predict_dir, binary_filename), binary_map)

                if create_visuals:
                    original_image = cv2.imread(image_path)
                    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

                    mask_image = None
                    if mask_dir and os.path.exists(mask_dir):
                        mask_path = os.path.join(mask_dir, f"{base_name}_mask.png")
                        if os.path.exists(mask_path):
                            mask_image = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                            mask_image = cv2.cvtColor(mask_image, cv2.COLOR_GRAY2RGB)

                    visual_result = self.create_visualization(original_image, prob_map, binary_map, mask_image)
                    visual_filename = f"{base_name}_visual.png"
                    visual_bgr = cv2.cvtColor(visual_result, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(os.path.join(visual_dir, visual_filename), visual_bgr)

                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{len(image_files)} images")

            except Exception as e:
                print(f"Failed on {image_file}: {e}")
                import traceback

                traceback.print_exc()
                continue

        print(f"Prediction finished. Results saved to {output_dir}")
        print(f"Prediction directory: {predict_dir}")
        if create_visuals:
            print(f"Visualization directory: {visual_dir}")


def main():
    parser = argparse.ArgumentParser(description="DeepLabV3+ prediction script")
    parser.add_argument("--model_path", type=str, required=True, help="Model weights path")
    parser.add_argument("--input_dir", type=str, required=True, help="Input image directory")
    parser.add_argument("--mask_dir", type=str, default="", help="Mask directory for visualization only")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--device", type=str, default="auto", help="Inference device: auto/cpu/cuda")
    parser.add_argument("--num_classes", type=int, default=2, help="Number of classes")
    parser.add_argument("--backbone", type=str, default="resnet50", choices=["mobilenet", "xception", "resnet50"], help="Backbone")
    parser.add_argument("--input_shape", type=int, nargs=2, default=[512, 512], help="Input image size: H W")
    parser.add_argument("--downsample_factor", type=int, default=16, help="Downsample factor")
    parser.add_argument("--no_visual", action="store_true", help="Disable visualization output")
    args = parser.parse_args()

    print("Starting DeepLabV3+ prediction")
    print(f"Input: {args.input_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Model: {args.model_path}")

    predictor = DeepLabV3Predictor(
        model_path=args.model_path,
        num_classes=args.num_classes,
        backbone=args.backbone,
        input_shape=tuple(args.input_shape),
        downsample_factor=args.downsample_factor,
        device=args.device,
    )

    start_time = time.time()
    predictor.predict_batch(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        mask_dir=args.mask_dir if not args.no_visual else None,
        create_visuals=not args.no_visual,
    )
    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f}s")


if __name__ == "__main__":
    main()
