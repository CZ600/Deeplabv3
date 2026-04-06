import sys

from train_unet_postprocessor_only import main as train_main


if __name__ == "__main__":
    default_args = [
        "train_unet_postprocessor_only.py",
        "--dataset-path",
        r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe",
        "--logs-dir",
        "./logs_unet_postprocessor_only",
        "--save-dir",
        "./checkpoints_unet_postprocessor_only",
        "--unet-weights",
        "./checkpoints_unet/best_epoch_weights.pth",
        "--epochs",
        "80",
        "--batch-size",
        "6",
        "--num-workers",
        "4",
        "--input-shape",
        "512",
        "512",
        "--base-c",
        "64",
        "--bilinear",
        "--pretrained",
        "--lr",
        "0.001",
        "--min-lr",
        "0.00001",
        "--optimizer",
        "adam",
        "--focal-loss",
        "--dice-loss",
        "--cls-weights",
        "--post-loss-weight",
        "0.3",
        "--post-iterations",
        "3",
        "--post-hidden-channels",
        "32",
        "--disable-direction-bridge",
        "--save-period",
        "5",
        "--eval-period",
        "1",
        "--num-classes",
        "2",
    ]
    sys.argv = default_args
    train_main()
