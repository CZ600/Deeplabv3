import os

# 定义路径
segmentation_class_dir = r"/root/autodl-fs/dataset/VOC2007/SegmentationClass"
segmentation_sets_dir = r"/root/autodl-fs/dataset/VOC2007/ImageSets/Segmentation"

# 定义要检查的文件列表
files_to_check = ["trainval.txt", "train.txt", "val.txt"]


def check_and_clean_files(segmentation_class_dir, segmentation_sets_dir, files_to_check):
    # 获取SegmentationClass文件夹中的所有文件
    existing_files = set(os.listdir(segmentation_class_dir))

    for file_name in files_to_check:
        file_path = os.path.join(segmentation_sets_dir, file_name)

        # 读取文件内容
        with open(file_path, 'r') as file:
            lines = file.readlines()

        # 检查每一行对应的文件是否存在
        valid_lines = []
        missing_images = []
        for line in lines:
            image_name = line.strip() + ".png"
            if image_name in existing_files:
                valid_lines.append(line)
            else:
                missing_images.append(line.strip())

        # 如果有缺失的图像，输出并更新文件
        if missing_images:
            print(f"在文件 {file_name} 中，以下图像不存在: {', '.join(missing_images)}")
            with open(file_path, 'w') as file:
                file.writelines(valid_lines)
        else:
            print(f"文件 {file_name} 中的所有图像都存在。")


# 执行检查与清理
check_and_clean_files(segmentation_class_dir, segmentation_sets_dir, files_to_check)