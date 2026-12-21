"""隐藏层激活函数"""
import numpy as np

def sigmoid(x):
    """sigmoid: 值越大返回越接近1，值越小返回接近于1，阶跃函数的平滑版"""
    return 1 / (1 + np.exp(-x))


def relu(x):
    """relu:输入大于0时，返回该值，小于0时，返回0"""
    return np.maximum(x, 0)


"""输出层激活函数"""
def idengity_function(x):
    """恒等函数"""
    return x


def softmax(x):
    """分类: 按行独立地把加权和转成概率分布(每行和为1)"""
    # 减去每行的最大值: 防止 exp 上溢(不加这个, 大输入会得到 nan)
    # axis=-1 按最后一维(每行)求, keepdims 保持维度以便广播相减，
    # 必须要keepdims，不然会损失axis=-1这个维度
    exp_a = np.exp(x - np.max(x, axis=-1, keepdims=True))
    # 每行除以自己的指数和, 批量输入(如 (100,10))也逐样本独立计算
    sum_exp_a = np.sum(exp_a, axis=-1, keepdims=True)
    return exp_a / sum_exp_a