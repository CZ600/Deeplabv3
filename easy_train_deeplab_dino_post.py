import sys

from train_deepglobe import main as train_main


if __name__ == "__main__":
    default_args = [
        "train_deepglobe.py",
        "--dataset-path", r"D:\project\pythonProject\Road_Identification\SAM2-UNet\deepglobe",
        "--logs-dir", "./logs_deeplab_dino_post",
        "--save-dir", "./checkpoints_deeplab_dino_post",
        "--epochs", "80",
        "--batch-size", "4",
        "--num-workers", "4",
        "--input-shape", "512", "512",
        "--backbone", "resnet50",
        "--downsample-factor", "16",
        "--lr", "0.007",
        "--min-lr", "0.00007",
        "--optimizer", "sgd",
        "--focal-loss",
        "--dice-loss",
        "--cls-weights",
        "--use-dino-postprocessor",
        "--post-loss-weight", "0.3",
        "--post-iterations", "3",
        "--post-hidden-channels", "32",
        "--bridge-kernel-size", "9",
        "--bridge-strength", "0.35",
        "--save-period", "5",
        "--eval-period", "1",
        "--num-classes", "2",
    ]
    sys.argv = default_args
    train_main()
