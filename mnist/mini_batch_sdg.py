"""mini-batch SGD: 用小批量随机梯度下降训练两层神经网络
流程: 每轮从 60000 张训练图里随机抽 batch_size 张 -> 算损失 -> 数值微分求梯度
      -> 沿负梯度方向更新全部参数 -> 重复, 周期性地在测试集上评估识别精度。
"""
import os
import sys
import numpy as np

# 把需要的目录加进模块搜索路径:
# mnist/     -> 为了 from dataset.mnist import load_mnist
# neural_network/ -> 为了 from two_layer_net import TwoLayerNet
#   (two_layer_net.py 自己又是同目录导入 activate_function 等, 所以必须整目录加上)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "neural_network")))

from dataset.mnist import load_mnist  # MNIST 数据下载/缓存/加载
from neural_network.two_layer_net_gradient import TwoLayerNet  # 两层网络(784->50->10)


def train(iters_num=10000, batch_size=100, lr=0.1, hidden_size=50):
    """mini-batch SGD 主训练循环
    iters_num:   参数更新的总次数;
    batch_size:  每次迭代随机抽取的样本数;
    lr:          学习率;
    hidden_size: 隐藏层神经元个数;
    返回: 训练好的网络和每次评估的 (迭代次数, 训练精度) 记录。
    """
    # 读取 MNIST: 像素归一化到 0~1, 标签转成 one-hot(如 5 -> [0,0,0,0,0,1,0,0,0,0])
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

    train_size = x_train.shape[0]  # 训练样本总数 60000, 抽样范围
    train_acc_list = []  # 记录每次评估时的训练精度, 用于观察学习曲线

    # 建网: 输入 784(28x28 展平) -> 隐藏 hidden_size -> 输出 10(数字0~9)
    network = TwoLayerNet(input_size=784, hidden_size=hidden_size, output_size=10)

    iter_per_epoch = max(train_size // batch_size, 1)  # 每"epoch"评估一次的间隔步数

    for i in range(iters_num):  # 主循环: 每次迭代完成"抽batch->求梯度->更新"
        # 随机抽 batch_size 个样本的下标(有放回, 这是随机梯度下降的"随机")
        batch_mask = np.random.choice(train_size, batch_size)
        x_batch = x_train[batch_mask]  # 这一批的图像 (batch_size, 784)
        t_batch = t_train[batch_mask]  # 这一批的正确解 (batch_size, 10)

        # 数值微分求梯度: 对 W1,B1,W2,B2 各求 dLoss/d参数
        # 注意: 这一步极慢(每个参数都要前向传播2次), 实际项目用反向传播
        grad = network.numerical_gradient(x_batch, t_batch)

        # SGD 参数更新: 每个参数沿负梯度方向走 lr 那么远
        for key in ("W1", "B1", "W2", "B2"):
            network.params[key] -= lr * grad[key]

        # 每 epoch(60000/100 = 600 步)评估一次精度, 观察训练是否在进步
        if i % iter_per_epoch == 0:
            train_acc = network.accuracy(x_train, t_train)  # 在整个训练集上算精度
            train_acc_list.append(train_acc)
            print(f"iter {i}: train acc = {train_acc:.4f}")

    return network, train_acc_list


if __name__ == "__main__":
    # 演示配置: 数值微分非常慢(每步约0.4s), 用小网络+少迭代让demo几分钟内跑完
    # 正式复现书里的结果(iters_num=10000, batch=100, hidden=50)需要反向传播, 见鱼书第5章
    net, acc_list = train(iters_num=300, batch_size=10, lr=0.1, hidden_size=10)
    print("训练精度记录:", acc_list)  # 应逐次上升, 说明网络确实在学

    # 最终成绩: 在从未参与训练的 10000 张测试图上算识别精度
    (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)[1]
    print(f"测试集精度: {net.accuracy(x_test, t_test):.4f}")
