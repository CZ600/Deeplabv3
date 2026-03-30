#!/bin/bash

# DeepGlobe Road Extraction - UNet Training Script
# 使用 UNet 模型训练 DeepGlobe 道路提取数据集

# 默认配置
DATASET_PATH="/root/autodl-fs/Deepglobe/deepglobe"
SAVE_DIR="./checkpoints_unet"
LOGS_DIR="/root/tf-logs/logs"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --dataset)
            DATASET_PATH="$2"
            shift 2
            ;;
        --save-dir)
            SAVE_DIR="$2"
            shift 2
            ;;
        --logs-dir)
            LOGS_DIR="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lr)
            LR="$2"
            shift 2
            ;;
        --base-c)
            BASE_C="$2"
            shift 2
            ;;
        --fp16)
            FP16="--fp16"
            shift
            ;;
        --focal-loss)
            FOCAL_LOSS="--focal-loss"
            shift
            ;;
        --dice-loss)
            DICE_LOSS="--dice-loss"
            shift
            ;;
        --freeze-encoder)
            FREEZE_ENCODER="--freeze-encoder"
            shift
            ;;
        --freeze-epochs)
            FREEZE_EPOCHS="--freeze-epochs $2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --dataset PATH       DeepGlobe dataset path (default: $DATASET_PATH)"
            echo "  --save-dir PATH      Directory to save checkpoints"
            echo "  --logs-dir PATH      Directory to save logs"
            echo "  --epochs N           Number of training epochs (default: 100)"
            echo "  --batch-size N       Batch size per GPU (default: 4)"
            echo "  --lr FLOAT           Initial learning rate (default: 0.007)"
            echo "  --base-c N           UNet base channels (default: 64)"
            echo "  --fp16               Use mixed precision training (FP16)"
            echo "  --focal-loss         Use focal loss for class imbalance"
            echo "  --dice-loss          Use dice loss"
            echo "  --freeze-encoder     Freeze encoder during initial training"
            echo "  --freeze-epochs N    Number of epochs to freeze encoder"
            echo "  --help               Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0 --epochs 50 --batch-size 8 --fp16"
            echo "  $0 --focal-loss --dice-loss --base-c 32"
            echo "  $0 --freeze-encoder --freeze-epochs 10 --lr 0.01"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# 设置默认值
EPOCHS=${EPOCHS:-100}
BATCH_SIZE=${BATCH_SIZE:-16}
LR=${LR:-0.00001}
BASE_C=${BASE_C:-64}
FP16=${FP16:-}
FOCAL_LOSS=${FOCAL_LOSS:-}
DICE_LOSS=${DICE_LOSS:-}
FREEZE_ENCODER=${FREEZE_ENCODER:-}
FREEZE_EPOCHS=${FREEZE_EPOCHS:-}

echo "====================================="
echo "DeepGlobe UNet Training Configuration"
echo "====================================="
echo "Dataset: $DATASET_PATH"
echo "Epochs: $EPOCHS"
echo "Batch Size: $BATCH_SIZE"
echo "Learning Rate: $LR"
echo "UNet Base Channels: $BASE_C"
echo "FP16: ${FP16:-Disabled}"
echo "Focal Loss: ${FOCAL_LOSS:-Disabled}"
echo "Dice Loss: ${DICE_LOSS:-Disabled}"
echo "Freeze Encoder: ${FREEZE_ENCODER:-Disabled}"
echo "Save Dir: $SAVE_DIR"
echo "Logs Dir: $LOGS_DIR"
echo "====================================="
echo ""

# 运行训练
python train_unet_deepglobe.py \
    --dataset-path "$DATASET_PATH" \
    --logs-dir "$LOGS_DIR" \
    --save-dir "$SAVE_DIR" \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --input-shape 512 512 \
    --num-workers 4 \
    --base-c $BASE_C \
    --save-period 5 \
    --eval-period 1 \
    --lr-decay-type cos \
    --seed 42 \
    $FP16 \
    $FOCAL_LOSS \
    $DICE_LOSS \
    $FREEZE_ENCODER \
    $FREEZE_EPOCHS
