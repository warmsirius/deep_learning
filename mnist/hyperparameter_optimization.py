# coding: utf-8
"""超参数随机搜索(hyperparameter optimization)
在指定范围内随机采样 (学习率 lr, 权重衰减 weight_decay) 组合,
每组在"训练集训练 + 验证集评估", 最后按验证精度排名, 画出前 20 名的精度曲线
这是调参的第一性做法: 手动网格太贵时, 先随机撒网找到"有希望的区域"
"""
import sys, os
sys.path.append(os.pardir)  # 为了导入父目录的文件而进行的设定
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "neural_network")))  # multi_layer_net/trainer/util 都在 ../neural_network/, 不加会 ImportError
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from multi_layer_net import MultiLayerNet
from util import shuffle_dataset
from trainer import Trainer

# 加载 MNIST 数据(normalize=True: 像素 0~255 归一化到 0~1, 训练更稳定;
# one_hot_label=True: 标签转成 one-hot 向量, cross_entropy_error 要求这种格式)
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

# 为了实现高速化，减少训练数据
# 完整搜索太慢: 只用前 500 个样本做实验, 足够分辨超参数好坏
x_train = x_train[:500]
t_train = t_train[:500]

# 分割验证数据
# 从训练数据中划出 20% 做验证集: 训练集训练、验证集打分,
# 搜索阶段绝不碰测试集, 防止"对着测试集调参"造成过拟合
validation_rate = 0.20
validation_num = int(x_train.shape[0] * validation_rate)  # 500*0.2=100; int() 必须有, 切片索引不接受浮点数
x_train, t_train = shuffle_dataset(x_train, t_train)  # 打乱后再切, 否则前 100 个可能是同类样本(验证集有偏)
x_val = x_train[:validation_num]        # 前 100 个 -> 验证集
t_val = t_train[:validation_num]
x_train = x_train[validation_num:]      # 剩下 400 个 -> 搜索用的训练集
t_train = t_train[validation_num:]


def __train(lr, weight_decay, epochs=50):
    """按给定超参数训练一轮, 返回(验证精度曲线, 训练精度曲线)
    lr: 学习率; weight_decay: L2 正则强度; epochs: 该轮训练的 epoch 数
    Trainer 的 x_test/t_test 参数传的是验证集, 所以 test_acc_list 实际是验证精度
    """
    network = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100, 100, 100],
                            output_size=10, weight_decay_lambda=weight_decay)
    trainer = Trainer(network, x_train, t_train, x_val, t_val,
                      epochs=epochs, mini_batch_size=100,
                      optimizer='sgd', optimizer_param={'lr': lr}, verbose=False)
    trainer.train()

    return trainer.test_acc_list, trainer.train_acc_list


# 超参数的随机搜索======================================
optimization_trial = 100  # 随机尝试 100 组超参数
results_val = {}          # 每组的验证精度曲线, 键 = "lr:..., weight decay:..."
results_train = {}        # 同键的训练精度曲线(画图与验证曲线对照)
for _ in range(optimization_trial):
    # 指定搜索的超参数的范围===============
    # 10 ** uniform(a, b): 在对数尺度上均匀采样——
    # 学习率/正则强度跨多个数量级, 线性采样几乎全落在同一档, 对数尺度才合理
    weight_decay = 10 ** np.random.uniform(-8, -4)  # 1e-8 ~ 1e-4
    lr = 10 ** np.random.uniform(-6, -2)            # 1e-6 ~ 1e-2
    # ================================================

    val_acc_list, train_acc_list = __train(lr, weight_decay)  # 用这组超参数完整训练一轮
    print("val acc:" + str(val_acc_list[-1]) + " | lr:" + str(lr) + ", weight decay:" + str(weight_decay))
    key = "lr:" + str(lr) + ", weight decay:" + str(weight_decay)  # 参数组合转成字符串当键(可读、可回溯)
    results_val[key] = val_acc_list
    results_train[key] = train_acc_list

# 绘制图形========================================================
print("=========== Hyper-Parameter Optimization Result ===========")
graph_draw_num = 20   # 只画验证精度最好的前 20 组
col_num = 5           # 每行 5 个子图
row_num = int(np.ceil(graph_draw_num / col_num))  # 行数 = 向上取整: 20/5 = 4 行
i = 0

# 按每组曲线的"最后一个值"(=最终验证精度)从高到低排序
for key, val_acc_list in sorted(results_val.items(), key=lambda x:x[1][-1], reverse=True):
    print("Best-" + str(i+1) + "(val acc:" + str(val_acc_list[-1]) + ") | " + key)

    plt.subplot(row_num, col_num, i+1)   # 第 i+1 格子图(下标从1开始)
    plt.title("Best-" + str(i+1))
    plt.ylim(0.0, 1.0)                   # 精度固定 0~1, 便于横向比较
    if i % 5: plt.yticks([])             # 每行只有第1列留 y 刻度, 其余删掉(排版紧凑)
    plt.xticks([])                       # epoch 数不重要, x 刻度全部删掉
    x = np.arange(len(val_acc_list))     # x 轴 = epoch 序号
    plt.plot(x, val_acc_list)            # 实线 = 验证精度
    plt.plot(x, results_train[key], "--")  # 虚线 = 训练精度(与验证线的差距反映过拟合程度)
    i += 1

    if i >= graph_draw_num:  # 画够前 20 名就停(排序后遍历全表, 只取前 20)
        break

plt.show()
