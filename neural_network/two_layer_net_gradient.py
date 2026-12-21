"""2层神经网络类求梯度"""

import numpy as np

from activate_function import softmax, sigmoid  # 输出层: 把加权和转成概率分布
from loss_function import cross_entropy_error  # 损失: 衡量预测与正确解的差距
from numerical_gradient import numerical_gradient # 数值微分求梯度

class TwoLayerNet:
    """2层神经网络：第一层100个，第二层50个，第三层输出层10个"""
    def __init__(self, input_size, hidden_size, output_size):
        """初始化参数"""
        self.params = {}
        self.params["W1"] = np.random.randn(input_size, hidden_size)
        self.params["B1"] = np.zeros(hidden_size)
        self.params["W2"] = np.random.randn(hidden_size, output_size)
        self.params["B2"] = np.zeros(output_size)


    def predict(self, x):
        W1, W2 = self.params["W1"], self.params["W2"]
        B1, B2 = self.params["B1"], self.params["B2"]
        a1 = np.dot(x, W1) + B1
        z1 = sigmoid(a1)

        a2 = np.dot(z1, W2) + B2
        y = softmax(a2)

        return y


    def loss(self, x, t):
        """损失函数"""
        y = self.predict(x)
        loss = cross_entropy_error(y, t)
        return loss

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        t = np.argmax(t, axis=1)
        return np.sum(y==t) / float(y.shape[0])

    def numerical_gradient(self, x, t):
        """数值微分求梯度"""
        grads = {}
        loss_W = lambda W: self.loss(x, t)

        grads["W1"] = numerical_gradient(loss_W, self.params["W1"])
        grads["B1"] =  numerical_gradient(loss_W, self.params["B1"])
        grads["W2"] = numerical_gradient(loss_W, self.params["W2"])
        grads["B2"] =  numerical_gradient(loss_W, self.params["B2"])
        return grads


if __name__ == "__main__":
    net = TwoLayerNet(input_size=784, hidden_size=100, output_size=10)
    x = np.random.rand(100, 784)
    y = net.predict(x)
    t = np.random.rand(100, 10)

    grads = net.numerical_gradient(x, t)
    print(grads)


    

