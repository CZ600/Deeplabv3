import os
import random
import numpy as np
from PIL import Image
from tqdm import tqdm

#-------------------------------------------------------#
#   想要增加测试集修改trainval_percent
#   修改train_percent用于改变验证集的比例 9:1
#
#   当前该库将测试集当作验证集使用，不单独划分测试集
#-------------------------------------------------------#
trainval_percent = 1
train_percent = 0.9
#-------------------------------------------------------#
#   指向VOC数据集所在的文件夹
#   默认指向根目录下的VOC数据集
#-------------------------------------------------------#
VOCdevkit_path = 'VOCdevkit'

if __name__ == "__main__":
    random.seed(0)
    print("Generate txt in ImageSets.")
    segfilepath = os.path.join(VOCdevkit_path, 'VOC2007/SegmentationClass')
    jpegfilepath = os.path.join(VOCdevkit_path, 'VOC2007/JPEGImages')
    saveBasePath = os.path.join(VOCdevkit_path, 'VOC2007/ImageSets/Segmentation')

    # 获取所有PNG文件
    total_seg = [seg for seg in os.listdir(segfilepath) if seg.endswith(".png")]
    if not total_seg:
        raise ValueError(f"未在 {segfilepath} 中找到任何PNG文件，请检查路径和文件后缀。")

    # 检查对应的JPEGImages是否存在
    valid_seg = []  # 存储有效的图片名称
    for seg in total_seg:
        jpg_name = seg[:-4] + '.jpg'  # 将PNG名称转换为JPG名称
        jpg_path = os.path.join(jpegfilepath, jpg_name)
        if os.path.exists(jpg_path):  # 检查对应的JPG文件是否存在
            valid_seg.append(seg)
        else:
            print(f"警告：未找到对应的JPG文件 {jpg_path}，跳过该图片。")

    if not valid_seg:
        raise ValueError("未找到任何有效的图片对（PNG和JPG文件成对存在），请检查数据集。")

    num = len(valid_seg)
    list_indices = range(num)
    tv = int(num * trainval_percent)
    tr = int(tv * train_percent)
    trainval = random.sample(list(list_indices), tv)
    train = random.sample(trainval, tr)

    print(f"Total valid images: {num}")
    print(f"Train and val size: {tv}")
    print(f"Train size: {tr}")

    # 打开文件并写入数据
    os.makedirs(saveBasePath, exist_ok=True)  # 确保保存路径存在
    with open(os.path.join(saveBasePath, 'trainval.txt'), 'w') as ftrainval, \
         open(os.path.join(saveBasePath, 'test.txt'), 'w') as ftest, \
         open(os.path.join(saveBasePath, 'train.txt'), 'w') as ftrain, \
         open(os.path.join(saveBasePath, 'val.txt'), 'w') as fval:

        for i in list_indices:
            name = valid_seg[i][:-4] + '\n'  # 去掉文件后缀
            if i in trainval:
                ftrainval.write(name)
                if i in train:
                    ftrain.write(name)
                else:
                    fval.write(name)
            else:
                ftest.write(name)

    print("Generate txt in ImageSets done.")

    print("Check datasets format, this may take a while.")
    print("检查数据集格式是否符合要求，这可能需要一段时间。")
    classes_nums = np.zeros([256], np.int64)

    for i in tqdm(list_indices):
        name = valid_seg[i]
        png_file_name = os.path.join(segfilepath, name)
        if not os.path.exists(png_file_name):
            raise ValueError(f"未检测到标签图片 {png_file_name}，请检查路径和文件是否存在。")

        try:
            png = Image.open(png_file_name)
            png = np.array(png, np.uint8)  # 转换为NumPy数组

            # 检查图像是否为灰度图或八位彩图
            if len(png.shape) > 2:
                print(f"警告：标签图片 {name} 的shape为 {png.shape}，不属于灰度图或八位彩图。")
                print("标签图片需要为灰度图或八位彩图，标签的每个像素点的值就是这个像素点所属的种类。")
                continue  # 跳过不符合格式的图像

            # 统计像素值分布
            classes_nums += np.bincount(png.reshape(-1), minlength=256)
        except Exception as e:
            print(f"处理图片 {name} 时发生错误: {e}")
            continue

    print("打印像素点的值与数量。")
    print('-' * 37)
    print("| %15s | %15s |" % ("Key", "Value"))
    print('-' * 37)
    for i in range(256):
        if classes_nums[i] > 0:
            print("| %15s | %15s |" % (str(i), str(classes_nums[i])))
            print('-' * 37)

    if classes_nums[255] > 0 and classes_nums[0] > 0 and np.sum(classes_nums[1:255]) == 0:
        print("检测到标签中像素点的值仅包含0与255，数据格式有误。")
        print("二分类问题需要将标签修改为背景的像素点值为0，目标的像素点值为1。")
    elif classes_nums[0] > 0 and np.sum(classes_nums[1:]) == 0:
        print("检测到标签中仅仅包含背景像素点，数据格式有误，请仔细检查数据集格式。")

    print("JPEGImages中的图片应当为.jpg文件、SegmentationClass中的图片应当为.png文件。")
    print("如果格式有误，参考:")
    print("https://github.com/bubbliiiing/segmentation-format-fix")