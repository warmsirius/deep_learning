# coding: utf-8
import sys, os
sys.path.append(os.pardir)  # 为了导入父目录的文件而进行的设定
import numpy as np
from collections import OrderedDict
from layers import Affine, Sigmoid, SoftmaxWithLoss, Relu  # 从同目录 layers.py 导入各层类
from numerical_gradient import numerical_gradient


class MultiLayerNet:
    """全连接的多层神经网络

    Parameters
    ----------
    input_size : 输入大小（MNIST的情况下为784）
    hidden_size_list : 隐藏层的神经元数量的列表（e.g. [100, 100, 100]）
    output_size : 输出大小（MNIST的情况下为10）
    activation : 'relu' or 'sigmoid'
    weight_init_std : 指定权重的标准差（e.g. 0.01）
        指定'relu'或'he'的情况下设定“He的初始值”
        指定'sigmoid'或'xavier'的情况下设定“Xavier的初始值”
    weight_decay_lambda : Weight Decay（L2范数）的强度
    """
    def __init__(self, input_size, hidden_size_list, output_size,
                 activation='relu', weight_init_std='relu', weight_decay_lambda=0):
        self.input_size = input_size              # 输入维度(如 MNIST 的 784)
        self.output_size = output_size            # 输出维度(如 MNIST 的 10 类)
        self.hidden_size_list = hidden_size_list  # 各隐藏层神经元数列表, 如 [100, 100, 100]
        self.hidden_layer_num = len(hidden_size_list)  # 隐藏层层数 = 列表长度
        self.weight_decay_lambda = weight_decay_lambda  # L2 正则强度(0 表示不做 weight decay)
        self.params = {}  # 所有权重/偏置集中存放: {"W1":..., "b1":..., "W2":...}, 供优化器统一更新

        # 初始化权重
        self.__init_weight(weight_init_std)  # 生成 W1..Wn / b1..bn 放入 self.params

        # 生成层
        activation_layer = {'sigmoid': Sigmoid, 'relu': Relu}  # 激活函数名 -> 类的映射, 字符串配置转对象
        self.layers = OrderedDict()  # 有序字典: 层的先后顺序即前向传播顺序, 反向时倒序即可
        for idx in range(1, self.hidden_layer_num+1):  # 每个隐藏层 = 一组 "Affine + 激活函数"
            self.layers['Affine' + str(idx)] = Affine(self.params['W' + str(idx)],
                                                      self.params['b' + str(idx)])  # 全连接层, 引用 params 里的权重
            self.layers['Activation_function' + str(idx)] = activation_layer[activation]()  # 同名激活层, 无参数

        idx = self.hidden_layer_num + 1  # 输出层编号排在所有隐藏层之后
        self.layers['Affine' + str(idx)] = Affine(self.params['W' + str(idx)],
            self.params['b' + str(idx)])  # 输出层只做 Affine, Softmax 放在损失层里合并计算

        self.last_layer = SoftmaxWithLoss()  # 最后一层: Softmax + 交叉熵一起算(数值上更稳定、梯度更简洁)

    def __init_weight(self, weight_init_std):
        """设定权重的初始值

        Parameters
        ----------
        weight_init_std : 指定权重的标准差（e.g. 0.01）
            指定'relu'或'he'的情况下设定“He的初始值”
            指定'sigmoid'或'xavier'的情况下设定“Xavier的初始值”
        """
        all_size_list = [self.input_size] + self.hidden_size_list + [self.output_size]  # 各层神经元数: [784, 100, ..., 10]
        for idx in range(1, len(all_size_list)):  # 相邻两层之间各一组 W/b, 共 len-1 组
            scale = weight_init_std               # 默认把传入值当高斯分布的标准差
            if str(weight_init_std).lower() in ('relu', 'he'):
                scale = np.sqrt(2.0 / all_size_list[idx - 1])  # 使用ReLU的情况下推荐的初始值
                # He 初始值: std = sqrt(2/前一层节点数), 前一层节点数越多权重越小, 抵消 ReLU 方差减半
            elif str(weight_init_std).lower() in ('sigmoid', 'xavier'):
                scale = np.sqrt(1.0 / all_size_list[idx - 1])  # 使用sigmoid的情况下推荐的初始值
                # Xavier 初始值: std = sqrt(1/前一层节点数), 让各层激活值分布大致保持一致

            self.params['W' + str(idx)] = scale * np.random.randn(all_size_list[idx-1], all_size_list[idx])  # W: (前层节点数, 本层节点数) 的高斯矩阵 × 缩放系数
            self.params['b' + str(idx)] = np.zeros(all_size_list[idx])  # b: 本层节点数的全零向量(偏置初始为 0 即可)

    def predict(self, x):
        """前向传播(不含 Softmax): 输入依次穿过 OrderedDict 里的每一层"""
        for layer in self.layers.values():  # 按注册顺序: Affine1 -> 激活1 -> ... -> Affine最后一层
            x = layer.forward(x)  # 每层吃进上一层的输出, 产出自己的输出(链式流水线)

        return x  # 最终是 Affine 输出的打分(logits), Softmax 留给损失层再算

    def loss(self, x, t):
        """求损失函数

        Parameters
        ----------
        x : 输入数据
        t : 教师标签

        Returns
        -------
        损失函数的值
        """
        y = self.predict(x)  # 先前向传播得到打分 y

        weight_decay = 0  # L2 正则项累加器
        for idx in range(1, self.hidden_layer_num + 2):  # 遍历所有 W(输出层编号 = 隐藏层数+1, 故 +2)
            W = self.params['W' + str(idx)]
            weight_decay += 0.5 * self.weight_decay_lambda * np.sum(W ** 2)  # 0.5*λ*||W||²: 权重越大罚得越重, 抑制过拟合

        return self.last_layer.forward(y, t) + weight_decay  # 总损失 = Softmax 交叉熵 + 正则项

    def accuracy(self, x, t):
        """计算识别精度: 预测正确的样本占比(0~1), 用于观察训练/测试效果"""
        y = self.predict(x)             # 前向传播得到各类打分
        y = np.argmax(y, axis=1)        # 每行取打分最大的下标作为预测类别(1维数组)
        if t.ndim != 1 : t = np.argmax(t, axis=1)  # t 若是 one-hot 矩阵也转成类别下标, 与 y 对齐

        accuracy = np.sum(y == t) / float(x.shape[0])  # 预测==标签的个数 / 样本总数
        return accuracy

    def numerical_gradient(self, x, t):
        """求梯度（数值微分）

        Parameters
        ----------
        x : 输入数据
        t : 教师标签

        Returns
        -------
        具有各层的梯度的字典变量
            grads['W1']、grads['W2']、...是各层的权重
            grads['b1']、grads['b2']、...是各层的偏置
        """
        loss_W = lambda W: self.loss(x, t)  # 数值微分需要"只吃一个 W"的损失函数; x/t 已闭包固定

        grads = {}  # 结果字典: {"W1":..., "b1":..., ...} 与 self.params 键一致
        for idx in range(1, self.hidden_layer_num+2):  # 逐个 W/b 用数值微分求梯度
            grads['W' + str(idx)] = numerical_gradient(loss_W, self.params['W' + str(idx)])  # 对 W 微扰求 (loss变化/W变化)
            grads['b' + str(idx)] = numerical_gradient(loss_W, self.params['b' + str(idx)])

        return grads

    def gradient(self, x, t):
        """求梯度（误差反向传播法）

        Parameters
        ----------
        x : 输入数据
        t : 教师标签

        Returns
        -------
        具有各层的梯度的字典变量
            grads['W1']、grads['W2']、...是各层的权重
            grads['b1']、grads['b2']、...是各层的偏置
        """
        # forward
        self.loss(x, t)  # 先完整跑一遍前向传播: 各层会记住 forward 时的输入/输出, 反向传播要用

        # backward
        dout = 1  # 反向传播起点: dL/dL = 1
        dout = self.last_layer.backward(dout)  # SoftmaxWithLoss 反推: 直接得到 dL/dy(交叉熵+Softmax 合并后结果极简)

        layers = list(self.layers.values())  # 取出全部层(有序字典的注册顺序)
        layers.reverse()  # 倒序: 反向传播要沿前向的相反方向, 从输出层走回输入层
        for layer in layers:
            dout = layer.backward(dout)  # 每层把上游梯度 dout 换算成对输入的梯度并继续往回传; Affine 层同时把 dW/db 存在自己身上

        # 设定
        grads = {}  # 结果字典: 从各 Affine 层身上回收反向传播算好的 dW/db
        for idx in range(1, self.hidden_layer_num+2):
            # 权重梯度要加上 L2 正则的导数 λ*W(对应 loss 里的 0.5*λ*||W||² 项)
            grads['W' + str(idx)] = self.layers['Affine' + str(idx)].dW + self.weight_decay_lambda * self.layers['Affine' + str(idx)].W
            grads['b' + str(idx)] = self.layers['Affine' + str(idx)].db  # 偏置不参与正则

        return grads