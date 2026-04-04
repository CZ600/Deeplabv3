import sys

from train_postprocessor_only import main as train_main


if __name__ == "__main__":
    default_args = [
        "train_postprocessor_only.py",
        "--dataset-path",
        "/root/autodl-fs/Deepglobe/deepglobe",
        "--logs-dir",
        "/root/tf-logs/logs",
        "--save-dir",
        "./checkpoint",
        "--deeplab-weights",
        "/root/autodl-tmp/Deeplabv3/checkpoint_deeplab_resnet50/best_epoch_weights.pth",
        "--epochs",
        "80",
        "--batch-size",
        "6",
        "--num-workers",
        "8",
        "--input-shape",
        "512",
        "512",
        "--backbone",
        "resnet50",
        "--downsample-factor",
        "16",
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
        # 禁用方向桥接模块
        "--disable-direction-bridge",
        # 不使用形态学后处理（可选，如需启用可注释掉下面这行）
        # "--disable-post-morphology",
        "--save-period",
        "5",
        "--eval-period",
        "1",
        "--num-classes",
        "2",
    ]
    sys.argv = default_args
    train_main()
