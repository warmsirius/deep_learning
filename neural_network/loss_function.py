"""损失函数: 以损失为线索找到最优权重(单个样本)
t: 都是one-hot向量
delta: 防止遇到log(0)导致后续无法计算

总结:
损失函数把"网络输出 y 与监督数据 t 的差距"量化成一个标量 E,
神经网络的学习目标就是找到让 E 尽量小的权重参数。
两种常用损失:
- 均方差: E = 0.5 * Σ(y_k - t_k)^2, 常用于回归问题;
- 交叉熵: E = -Σ t_k * log(y_k + δ), 常用于分类问题,
  它只看正确类别的预测概率: 概率越接近1损失越小, 越接近0损失越大(趋于无穷),
  因此对"错误但自信"的预测惩罚很重。
注意: 当前实现是单样本/一次性求和版本; 做 mini-batch 训练时应除以
batch_size 取平均(见 mnist/mini_batch_cross_entropy_error.py), 否则
损失值会随batch大小波动, 不利于比较和设定学习率。
"""
import numpy as np


def mean_squared_error(y, t):
    """均方差损失函数"""
    # 逐元素求差的平方: (y_k - t_k)^2, 求和后乘 1/2
    # (乘1/2是为了对E对y求导时消去系数2, 不影响优化方向)
    return 0.5 * np.sum((y - t) ** 2)


def cross_entropy_error(y, t):
    """交叉熵损失函数: 支持单样本和任意大小的batch(多维输入)
    y: softmax输出的概率; t: one-hot标签
    单样本返回单样本损失; batch输入返回按batch_size平均的损失,
    保证损失/梯度不随batch大小波动"""
    delta = 1e-7  # 极小值, 防止 y 中出现0时 log(0) 变为 -inf 导致无法计算
    # t * np.log(y + delta): one-hot下只有正确类别保留 log 概率, 其余乘0屏蔽;
    # ndim>1 说明是batch输入(形状 (N, 类别数)), 除以 N 取平均;
    # 单样本(ndim==1)除以1, 行为与原来一致
    batch_size = y.shape[0] if y.ndim > 1 else 1
    return np.sum(-t * np.log(y + delta)) / batch_size