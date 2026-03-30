#!/bin/bash
# UNet DeepGlobe 完整评估流程脚本
# 1. 预测测试集
# 2. 精度评估
# 3. 打包结果

set -e  # 遇到错误立即退出

echo "============================================"
echo "UNet DeepGlobe 完整评估流程"
echo "============================================"

# 路径配置
MODEL_PATH="/root/autodl-tmp/DeeplabV3/checkpoints_unet/best_epoch_weights.pth"
TEST_DATA_DIR="/root/autodl-fs/Deepglobe/deepglobe/test/data"
TEST_MASK_DIR="/root/autodl-fs/Deepglobe/deepglobe/test/seg"
OUTPUT_DIR="/root/autodl-tmp/unet_deepglobe_results"
FINAL_ZIP="/root/autodl-tmp/DeeplabV3/Unet_Deepglobe_100batch.zip"

# 检查模型文件
if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ 错误：模型文件不存在: $MODEL_PATH"
    exit 1
fi

echo "✓ 模型文件: $MODEL_PATH"
echo "✓ 测试数据: $TEST_DATA_DIR"
echo "✓ 测试标签: $TEST_MASK_DIR"
echo "✓ 输出目录: $OUTPUT_DIR"
echo ""

# 步骤1: 执行预测
echo "============================================"
echo "步骤 1/3: 执行预测"
echo "============================================"

python /root/autodl-tmp/DeeplabV3/predict_unet_deepglobe.py \
    --model_path "$MODEL_PATH" \
    --input_dir "$TEST_DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --mask_dir "$TEST_MASK_DIR" \
    --device auto \
    --confidence_threshold 0.5 \
    --base_c 64

if [ $? -ne 0 ]; then
    echo "❌ 预测步骤失败"
    exit 1
fi

echo "✓ 预测完成"
echo ""

# 步骤2: 执行精度评估
echo "============================================"
echo "步骤 2/3: 执行精度评估"
echo "============================================"

# 使用DinoUnet的val.py进行评估
PRED_DIR="$OUTPUT_DIR/predictions"

if [ ! -d "$PRED_DIR" ]; then
    echo "❌ 错误：预测结果目录不存在: $PRED_DIR"
    exit 1
fi

python /root/autodl-tmp/DinoUnet/val.py \
    --pred_folder "$PRED_DIR" \
    --mask_folder "$TEST_MASK_DIR" \
    --output_dir "$OUTPUT_DIR"

if [ $? -ne 0 ]; then
    echo "⚠️ 评估步骤出现异常，但继续打包"
fi

echo "✓ 评估完成"
echo ""

# 步骤3: 打包结果
echo "============================================"
echo "步骤 3/3: 打包结果"
echo "============================================"

echo "正在打包预测和可视化结果..."

# 创建临时目录用于打包
TEMP_DIR="/tmp/unet_pack_$$"
mkdir -p "$TEMP_DIR"

# 复制predictions和visualizations目录
if [ -d "$OUTPUT_DIR/predictions" ]; then
    cp -r "$OUTPUT_DIR/predictions" "$TEMP_DIR/"
    echo "✓ 已复制 predictions 目录"
fi

if [ -d "$OUTPUT_DIR/visualizations" ]; then
    cp -r "$OUTPUT_DIR/visualizations" "$TEMP_DIR/"
    echo "✓ 已复制 visualizations 目录"
fi

# 复制评估报告
if [ -f "$OUTPUT_DIR/evaluation_metrics.txt" ]; then
    cp "$OUTPUT_DIR/evaluation_metrics.txt" "$TEMP_DIR/"
    echo "✓ 已复制评估报告"
fi

# 创建ZIP压缩包
cd "$TEMP_DIR"
zip -r "$FINAL_ZIP" .

echo ""
echo "✓ 打包完成!"
echo "📦 压缩包路径: $FINAL_ZIP"
echo ""

# 显示压缩包信息
if [ -f "$FINAL_ZIP" ]; then
    echo "压缩包内容统计:"
    unzip -l "$FINAL_ZIP" | tail -5
    echo ""
    echo "文件大小: $(du -h "$FINAL_ZIP" | cut -f1)"
fi

# 清理临时目录
rm -rf "$TEMP_DIR"

echo ""
echo "============================================"
echo "🎉 完整评估流程执行完毕!"
echo "============================================"
echo ""
echo "输出摘要:"
echo "  - 预测结果: $OUTPUT_DIR/predictions/"
echo "  - 可视化结果: $OUTPUT_DIR/visualizations/"
echo "  - 评估报告: $OUTPUT_DIR/evaluation_metrics.txt"
echo "  - 最终压缩包: $FINAL_ZIP"
echo ""
