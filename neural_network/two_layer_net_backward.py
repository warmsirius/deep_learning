"""2层神经网络类: 反向传播求梯度(对比 two_layer_net_gradient.py 的数值微分版, 快几个数量级)
结构: Affine1 -> Relu1 -> Affine2 -> SoftmaxWithLoss, 每层自己负责 forward/backward
"""

import numpy as np
from collections import OrderedDict

from layers import Affine, SoftmaxWithLoss, Relu
from numerical_gradient import numerical_gradient  # 数值微分函数: 方法版实现依赖它


class TwoLayerNet:
    """2层神经网络(反向传播版): 输入层 -> 隐藏层 -> 输出层"""

    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        """初始化参数和各层
        weight_init_std: 权重初始值的标准差——太大会激活饱和, 太小梯度传不动, 书中用0.01"""
        # 初始化权重
        self.params = {}  # 所有可学习参数集中存放
        self.params["W1"] = weight_init_std * np.random.randn(input_size, hidden_size)  # 第1层权重
        self.params["b1"] = np.zeros(hidden_size)  # 第1层偏置初始为0
        self.params["W2"] = weight_init_std * np.random.randn(hidden_size, output_size)  # 第2层权重
        self.params["b2"] = np.zeros(output_size)  # 第2层偏置

        # 生成层(按正向传播顺序); dict(3.7+)保持插入顺序, 作用同书里的 OrderedDict
        self.layers = OrderedDict()
        self.layers["Affine1"] = Affine(self.params["W1"], self.params["b1"])  # 仿射层1
        self.layers["Relu1"] = Relu()  # 激活层
        self.layers["Affine2"] = Affine(self.params["W2"], self.params["b2"])  # 仿射层2
        self.lastLayer = SoftmaxWithLoss()  # 最后一层: softmax+交叉熵合并层, 单独放(反向传播起点)

    def predict(self, x):
        """正向传播: 输入依次穿过每一层, 返回加权和(不含softmax, 概率化在lastLayer里)"""
        for layer in self.layers.values():
            x = layer.forward(x)  # 每层的输出作为下一层的输入
        return x

    def loss(self, x, t):
        """损失: 先predict正向传播到倒数第二层, 再过lastLayer算交叉熵
        这一步顺便完成lastLayer的正向传播(缓存y和t), 之后才能直接backward"""
        y = self.predict(x)
        return self.lastLayer.forward(y, t)  # bug修复: 原来写成 self.lastLayer.loss(), 该类没有loss方法

    def accuracy(self, x, t):
        """识别精度: 预测类别与正确类别一致的比例(0~1)"""
        y = self.predict(x)  # 每个样本的加权和
        y = np.argmax(y, axis=1)  # 每行取最大值下标 = 预测类别
        if t.ndim != 1:  # 标签是one-hot时也转成类别下标; 已是标签形式则直接用
            t = np.argmax(t, axis=1)
        accuracy = np.sum(y == t) / float(x.shape[0])  # 命中数 / 样本数
        return accuracy

    def gradient(self, x, t):
        """反向传播求梯度: 接口与数值微分版相同, 但速度快几个数量级
        流程: 先loss()做一次完整正向传播(各层缓存中间值),
        再从输出端 dout=1 开始逆序过层, 各层把 dW/db 存在自己身上"""
        # forward: 完整正向传播, 各层缓存中间值(反向传播的前提)
        self.loss(x, t)

        # backward: 从输出端开始, 按正向的逆序逐层回传导数
        dout = 1  # 反向传播起点: dL/dL = 1
        dout = self.lastLayer.backward(dout)  # 最后层输出 (y-t)/batch

        layers = list(self.layers.values())
        layers.reverse()  # 逆序: Affine2 -> Relu1 -> Affine1
        for layer in layers:
            dout = layer.backward(dout)  # 每层把 dW/db 存在自己身上, dx 继续往前传

        # 设定grad: 从各层身上收集梯度, 拼成 {参数名: 梯度} 字典
        grads = {}
        grads["W1"] = self.layers["Affine1"].dW  # dL/dW1
        grads["b1"] = self.layers["Affine1"].db  # dL/db1
        grads["W2"] = self.layers["Affine2"].dW  # dL/dW2
        grads["b2"] = self.layers["Affine2"].db  # dL/db2
        return grads

    def numerical_gradient(self, x, t):
        """数值微分版求梯度: 接口与 gradient() 完全相同, 但极慢
        用途: 验证反向传播实现的正确性(开发期对照), 正式训练一律用 gradient()
        注意: 方法名与模块级导入的 numerical_gradient 函数同名不冲突——
        方法体内的 numerical_gradient(...) 仍然解析到模块级函数"""
        loss_W = lambda _: self.loss(x, t)  # 目标函数: 参数任意, 损失只随当前缓存参数变化

        grads = {}  # 对每个参数(任意形状)求数值梯度, 结果形状与参数相同
        grads["W1"] = numerical_gradient(loss_W, self.params["W1"])  # dL/dW1
        grads["b1"] = numerical_gradient(loss_W, self.params["b1"])  # dL/db1
        grads["W2"] = numerical_gradient(loss_W, self.params["W2"])  # dL/dW2
        grads["b2"] = numerical_gradient(loss_W, self.params["b2"])  # dL/db2
        return grads


if __name__ == "__main__":
    # 自测: 反向传播梯度 vs 数值微分梯度(用本类的 numerical_gradient 方法), 应基本一致
    # 小网络小batch: 数值微分每个参数要2次前向传播, 规模小才跑得快
    net = TwoLayerNet(input_size=10, hidden_size=5, output_size=3)
    x = np.random.rand(2, 10)  # batch=2
    t = np.eye(3)[np.random.choice(3, 2)]  # 随机 one-hot 标签

    grad_bp = net.gradient(x, t)  # 反向传播版梯度
    grad_num = net.numerical_gradient(x, t)  # 数值微分版梯度(本类方法, 标准答案)
    for key in ("W1", "b1", "W2", "b2"):
        diff = np.abs(grad_bp[key] - grad_num[key]).max()
        print(f"{key}: max |backprop - numerical| = {diff:.3e}")  # 应接近0