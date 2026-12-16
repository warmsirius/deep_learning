"""mini-batch交叉熵误差

本质上是计算正确位置的概率的对数和:
    E = -1/N * Σ Σ t_k * log(y_k + δ)     (k为类别, N为batch大小)
one-hot时 t_k 只有正确类别为1, 等价于只对正确类别取 log;
标签形式则直接用标签作为列索引取出正确类别的概率。

注意:
- y 是网络的 softmax 输出(概率), t 是监督数据;
- log 里加 1e-7 是防止 log(0) 溢出为 -inf;
- 单个样本(ndim==1)统一 reshape 成 (1, 特征数), 让两种情况共用一套代码。
"""

import numpy as np


def cross_entropy_error_onehot(y, t):
    """mini-batch交叉熵损失(t为one-hot表示)"""
    if y.ndim == 1:  # 当y为单个样本(一维)时, 补一个batch维度变成(1, 类别数)
        t = t.reshape(1, t.size)  # 监督数据同样升维, 保持y和t形状一致
        y = y.reshape(1, y.size)  # y变为(1, 类别数)
    batch_size = y.shape[0]  # 第0维的长度就是batch里样本的个数
    # t * np.log(y + 1e-7): one-hot下非正确类别乘0被屏蔽, 只留下正确类别的log概率;
    # 对所有样本、所有类别求和后除以batch_size, 得到平均交叉熵误差
    return -np.sum(t * np.log(y + 1e-7)) / batch_size


def cross_entropy_error_label(y, t):
    """mini-batch交叉熵损失(t为标签表示)"""
    if y.ndim == 1:  # 当y为单个样本(一维)时, 补一个batch维度变成(1, 类别数)
        t = t.reshape(1, t.size)  # 标签升维为(1, 1)
        y = y.reshape(1, y.size)  # y变为(1, 类别数)
    batch_size = y.shape[0]  # 第0维的长度就是batch里样本的个数
    # y[np.arange(batch_size), t]: 用行索引[0,1,...,N-1]和标签列索引t,
    # 从y中取出每个样本"正确类别"对应的概率, 得到长度为batch_size的一维数组;
    # 再取log求和、取负、按batch_size平均
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size


def mse_one_hot(y, t):
    """mse one-hot版本"""
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)
    batch_size = y.shape[0]
    return 0.5 *  np.sum((y-t) ** 2) / batch_size


def mse_label(y, t):
    """mse 标签版本"""
    if y.ndim == 1:
            t = t.reshape(1, t.size)
            y = y.reshape(1, y.size)
    batch_size = y.shape[0]
    # 整数标签 -> one-hot，形状 (batch, 类别)
    # np.eye(n) 是一个普通 ndarray，形状 (n, n)。
    # 对它做 M[t] 就是 numpy 的花式索引（fancy indexing）：
    #   t 是整数数组，numpy 就把 t 里每个整数当作行号，依次取出对应行，拼成新数组。
    t_onehot = np.eye(y.shape[1])[t]
    return 0.5 * np.sum((y - t_onehot) ** 2) / batch_size
    