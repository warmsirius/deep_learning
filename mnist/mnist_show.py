# 显示 MNIST 数据集里的第一张训练图（《深度学习入门》mnist_show.py）
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # 相对脚本定位，与运行目录无关

import numpy as np                     # 数值计算
from dataset.mnist import load_mnist   # 自己写的加载器（同目录 dataset/mnist.py）
from PIL import Image                  # Pillow 库，用来把数组显示成图片


def img_show(img):
    # fromarray：把 numpy 数组转换成 PIL 图像对象
    # np.uint8：确保像素是 0~255 的整数（PIL 的灰度图要求 uint8 类型）
    pil_img = Image.fromarray(np.uint8(img))
    # show()：弹出系统默认图片查看器显示这张图
    pil_img.show()


# load_mnist 参数：flatten=True → 图像按 (N, 784) 一维返回；normalize=False → 像素保持 0~255 原始值
# 返回值解包：(训练图, 训练标签), (测试图, 测试标签)
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=True, normalize=False)

img = x_train[0]   # 取第 1 张训练图，此时是展平的一维数组 (784,)，784 = 28×28 个像素
label = t_train[0] # 取第 1 张训练图对应的标签（0~9 的数字），x_train[0] 这张图是数字 5
print(label)       # 打印标签：5 —— 用来和弹出的图片对照验证

print(img.shape)   # (784,)：展平状态下只有一维，直接显示会是一条 1×784 的细线
img = img.reshape(28, 28)  # 还原成 28×28 二维网格，PIL 才能按"图"渲染
print(img.shape)   # (28, 28)：确认形状已还原
img_show(img)      # 把还原后的图交给 PIL 弹窗显示
