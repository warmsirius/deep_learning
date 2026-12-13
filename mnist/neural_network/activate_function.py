# 激活函数集合（《深度学习入门》 neural_network/activate_function.py）
import numpy as np


def sigmoid(x):
    """sigmoid 激活函数：把任意实数压到 (0,1) 区间
    公式: h(x) = 1 / (1 + exp(-x))"""
    return 1 / (1 + np.exp(-x))


def softmax(a):
    """softmax 激活函数：把一组实数转换成总和为 1 的概率分布
    公式: exp(a_k) / Σ exp(a_i)"""
    c = np.max(a)              # 防止 exp 溢出：减去最大值不改变结果（各元素同减常数）
    exp_a = np.exp(a - c)      # 指数化
    sum_exp_a = np.sum(exp_a)  # 分母：所有指数项之和
    return exp_a / sum_exp_a   # 归一化成概率
