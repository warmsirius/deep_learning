# 用预训练的三层神经网络对 MNIST 测试集做推理，统计识别准确率
#（《深度学习入门》ch3 的 neuralnet_mnist.py；只有前向传播，不含训练）

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # 相对脚本定位，与运行目录无关
import pickle                        # 读 sample_weight.pkl 预训练权重
import numpy as np                   # 矩阵乘法、argmax 等数值计算
from dataset.mnist import load_mnist                       # 自己写的 MNIST 加载器
from neural_network.activate_function import sigmoid, softmax  # 隐藏层/输出层激活函数


def get_data():
    """加载测试数据，返回 (测试图像, 测试标签)"""
    # normalize=True  → 像素 0~255 归一化到 0.0~1.0（神经网络输入习惯，也利于数值稳定）
    # flatten=True    → 图像展平成一维 (N, 784)，全连接层需要
    # one_hot_label=False → 标签保持单个数字（如 7），不转 one-hot
    # 训练数据 x_train/t_train 在本脚本用不到，只是按函数约定接收
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=False)
    return x_test, t_test            # 只返回推理要用的测试集：图像 (10000, 784) + 标签 (10000,)


def init_network():
    """载入预训练好的网络权重，返回权重字典"""
    # 相对脚本定位权重文件（现在放在 dataset/ 下），与运行目录无关
    weight_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "sample_weight.pkl")
    with open(weight_path, "rb") as f:
        network = pickle.load(f)     # 还原出字典: {W1,W2,W3,b1,b2,b3}，本书作者已训练好的权重
    return network


def predict(network, x):
    """前向传播：一张图 x (784,) → 输出 10 个类别的概率 y (10,)"""
    # 从字典取出三层网络的权重 W 和偏置 b
    W1, W2, W3 = network["W1"], network["W2"], network["W3"]   # (784,50), (50,100), (100,10)
    b1, b2, b3 = network["b1"], network["b2"], network["b3"]   # (50,), (100,), (10,)

    # 第 1 层：a = x·W + b，激活后输出 (784,) → (50,)
    a1 = np.dot(x, W1) + b1        # 加权求和（仿射变换）
    z1 = sigmoid(a1)               # 隐藏层激活函数

    # 第 2 层：(50,) → (100,)
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)

    # 第 3 层（输出层）：(100,) → (10,)，对应数字 0~9 各自的得分
    a3 = np.dot(z2, W3) + b3
    y = softmax(a3)                # 转成总和为 1 的概率分布，如 [0.01, 0.02, ..., 0.83, ...]

    return y


if __name__ == "__main__":
    x, t = get_data()              # x: (10000, 784) 测试图，t: (10000,) 正确答案
    network = init_network()       # 载入预训练权重（只做一次，predict 里反复使用）

    # ================单张逐个运算================
    accuracy_cnt = 0               # 预测正确的计数器
    for i in range(len(x)):        # 逐张预测全部 10000 张测试图
        y = predict(network, x[i])       # 前向传播，得到 10 个类别的概率
        p = np.argmax(y)                 # 取概率最大的下标，即网络给出的答案（0~9）
        if p == t[i]:                    # 答对了
            accuracy_cnt += 1            # 计数 +1

    # ================100张逐批运算================
    accuracy_cnt = 0               # 预测正确的计数器
    # 批处理 batch：一次打包 100 张图一起前向传播，比逐张快得多
    batch_size = 100                                          # 每批图片数
    for i in range(0, len(x), batch_size):                    # i = 0, 100, 200, ..., 9900
        x_batch = x[i:i+batch_size]           # 取出这一批的 100 张图 → (100, 784)
        y_batch = predict(network, x_batch)   # 批量前向传播 → (100, 10)：100 张图各自的 10 个概率
        p = np.argmax(y_batch, axis=1)        # 每行取概率最大的下标 → (100,)：100 张图各自的答案
        # 逐元素比较 100 个预测和 100 个标签，True=1，sum 累加答对数量
        accuracy_cnt += np.sum(t[i:i+batch_size] == p)

    # 正确数 / 总数 = 准确率，预期约 0.9352
    print("Accuracy:" + str(float(accuracy_cnt) / len(x)))
