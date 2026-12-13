"""隐藏层激活函数"""
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(x, 0)


"""输出层激活函数"""
def idengity_function(x):
    """恒等函数"""
    return x


def softmax(x):
    """分类:现实中输出层函数一般省略该函数"""
    exp_a = np.exp(x)
    sum_exp_a = np.sum(exp_a)
    return exp_a / sum_exp_a