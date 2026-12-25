# 优化器update统一参数: params, grads


"""优化器之随机梯度下降(SGD): 沿梯度反方向更新参数的最基本优化方法
更新公式: W = W - lr * dL/dW
用法(与后面的 Momentum/Adam 等优化器接口一致, 可互相替换):
    optimizer = SGD(lr=0.1)
    optimizer.update(network.params, grads)
"""

class SGD:
    """随机梯度下降(Stochastic Gradient Descent)
    "随机"指每次更新只用随机抽出的一小批样本(batch)的梯度,
    而不是全部样本——大批量太慢, 小批量带噪声反而有正则效果
    """
    def __init__(self, lr=0.01):
        """lr: 学习率(learning rate), 每次沿负梯度走多远
        太大->越过最小值来回震荡甚至发散; 太小->收敛太慢"""
        self.lr = lr  # 把学习率存成实例属性, update 时要用

    def update(self, params, grads):
        """执行一步参数更新
        params: 参数字典, 如 {"W1": ..., "b1": ...}; 会被原地修改
        grads:  梯度字典, 键与 params 相同, 值形状也相同
        """
        for key in params.keys():  # 遍历每个参数(W1/b1/W2/b2...)
            # 原地更新(-=): params[key] 是 ndarray, -= 直接改数组本身,
            # 网络各层持有的引用能同步看到新值;
            # 若写成 params[key] = params[key] - ..., 会换成新数组导致层与参数脱钩
            params[key] -= self.lr * grads[key]

import numpy as np

class Momentum:
    """带动量的随机梯度下降(Momentum SGD)
    在 SGD 基础上引入"速度"概念: 更新方向是过去所有梯度的指数加权平均,
    像小球带惯性滚下坡——方向一致的梯度不断加速, 来回震荡的梯度相互抵消
    更新公式:
        v = momentum * v - lr * dL/dW   (速度: 保留一部分旧速度 + 新梯度)
        W = W + v                       (位置: 沿速度前进)
    用法(接口与 SGD 一致, 可互相替换):
        optimizer = Momentum(lr=0.1, momentum=0.9)
        optimizer.update(network.params, grads)
    """
    def __init__(self, lr=0.01, momentum=0):
        """lr: 学习率, 含义同 SGD
        momentum: 动量系数, 通常取 0.9; 表示每步保留多少"旧速度"
        0 等价于普通 SGD; 越接近 1 惯性越强(太大易冲过最小值)"""
        self.lr = lr          # 学习率, 存成实例属性供 update 使用
        self.momentum = momentum  # 旧速度的保留比例, 0~1 之间
        self.v = None         # 速度字典 {"W1": ..., "b1": ...}, 首次 update 时才初始化

    def update(self, params, grads):
        """执行一步参数更新(接口与 SGD.update 相同)
        params: 参数字典, 会被原地修改
        grads:  梯度字典, 键与 params 相同
        """
        if self.v is None:  # 第一次调用时速度还是空的
            self.v = {}     # 为每个参数建一个同形状的全零速度, 之后逐步累积
            for key, val in params.items():
                self.v[key] = np.zeros_like(val)  # 与参数同形状、同类型(dtype)的零数组

        for key in params:  # 遍历每个参数, 逐个更新速度和参数
            # 先更新速度: 新速度 = 动量*旧速度 - 学习率*当前梯度
            # 注意是"减梯度": 梯度指向损失上升最快方向, 速度要沿反方向积累
            self.v[key] = self.momentum * self.v[key] - self.lr * grads[key]
            # 再沿新速度前进: 原地更新(+=), 保证各层持有的引用能看到新值
            params[key] += self.v[key]
