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
