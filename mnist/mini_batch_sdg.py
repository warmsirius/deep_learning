"""mini-batch SGD(反向传播版): 用反向传播代替数值微分训练两层网络
与 mini_batch_sdg.py 唯一区别: 求梯度调用 network.gradient()(反向传播, 快几个数量级),
所以可以用书里的正式参数(10000步/batch100)在几分钟内跑完。
"""
import os
import sys
import numpy as np

# 把需要的目录加进模块搜索路径(与 mini_batch_sdg.py 相同的方案):
# mnist/         -> 为了 from dataset.mnist import load_mnist
# neural_network/ -> 为了 from two_layer_net_backward import TwoLayerNet
#   (该文件自身用同目录导入 layers/activate_function 等, 所以必须整目录加上)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "neural_network")))

from dataset.mnist import load_mnist  # MNIST 数据下载/缓存/加载
from two_layer_net_backward import TwoLayerNet  # 反向传播版两层网络
from optimizer import SGD, Momentum, AdaGrad, RmsProp, Adam


def train(iters_num=10000, batch_size=100, lr=0.1, hidden_size=50):
    """mini-batch SGD 主训练循环(反向传播版)
    iters_num:   参数更新总次数; batch_size: 每批样本数; lr: 学习率;
    hidden_size: 隐藏层神经元个数;
    返回: 训练好的网络、每epoch的训练精度和测试精度记录。
    """
    # 读入 MNIST: 像素归一化到0~1, 标签转 one-hot(SoftmaxWithLoss 的 backward 用 (y-t), 必须 one-hot)
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

    network = TwoLayerNet(input_size=784, hidden_size=hidden_size, output_size=10)  # 建网
    train_size = x_train.shape[0]  # 训练样本总数 60000, 抽样范围
    train_loss_list = []  # 每步的损失记录(观察训练曲线)
    train_acc_list = []   # 每epoch的训练集精度
    test_acc_list = []    # 每epoch的测试集精度(泛化能力的真实指标)

    iter_per_epoch = max(train_size // batch_size, 1)  # 每过一遍训练集的步数(600), 作为评估间隔

    
    lr = 0.1
    # optimizer = SGD(lr)
    # optimizer = Momentum(lr, momentum=0.9)
    # optimizer = AdaGrad(lr)
    # optimizer = RmsProp(lr=lr, p=0.9)
    optimizer = Adam()



    for i in range(iters_num):  # 主循环: 每次迭代"抽batch->求梯度->更新"
        # 随机抽 batch_size 个样本的下标(有放回, 这是随机梯度下降的"随机")
        batch_mask = np.random.choice(train_size, batch_size)
        x_batch = x_train[batch_mask]  # 这一批图像 (100, 784)
        t_batch = t_train[batch_mask]  # 这一批正确解 (100, 10)

        # 反向传播法求梯度: 快几个数量级, 这是与数值微分版的唯一区别
        grad = network.gradient(x_batch, t_batch)

        # SGD 参数更新: 必须用 grad[key](grad是字典)且原地更新 -=,
        # 原地改才能让 Affin 层与 params 共享同一份数组
        optimizer.update(network.params, grad)

        # 记录"更新后参数"在本批样本上的损失(观察是否在下降)
        loss = network.loss(x_batch, t_batch)
        train_loss_list.append(loss)

        # 每 epoch(600步)评估一次: 训练精度看是否欠拟合, 测试精度看是否过拟合
        if i % iter_per_epoch == 0:
            train_acc = network.accuracy(x_train, t_train)  # 在全部60000张上评估
            test_acc = network.accuracy(x_test, t_test)     # 在10000张测试图上评估
            train_acc_list.append(train_acc)
            test_acc_list.append(test_acc)
            print(f"iter {i}: train acc = {train_acc:.4f}, test acc = {test_acc:.4f}")

    return network, train_acc_list, test_acc_list


if __name__ == "__main__":
    # 书中正式参数, 反向传播版跑得动: 10000步约97%+, 本机约几分钟
    net, train_acc, test_acc = train(iters_num=10000, batch_size=100, lr=0.1, hidden_size=50)
    print(f"最终: train acc = {train_acc[-1]:.4f}, test acc = {test_acc[-1]:.4f}")