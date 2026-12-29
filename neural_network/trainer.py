# coding: utf-8
import sys, os
sys.path.append(os.pardir)  # 为了导入父目录的文件而进行的设定
import numpy as np
from optimizer import *


class Trainer:
    """进行神经网络的训练的类
    把"数据 -> mini-batch -> 求梯度 -> 优化器更新 -> 每 epoch 评估精度"这套
    训练循环封装起来, 与具体网络/优化器解耦: 传入任何有
    gradient/params/accuracy/loss 接口的网络和任何优化器都能跑

    Parameters
    ----------
    network : 具备 gradient(x,t)/params/accuracy(x,t)/loss(x,t) 接口的网络对象
    x_train, t_train : 训练数据与标签
    x_test, t_test : 测试数据与标签(每个 epoch 结束时评估精度用)
    epochs : epoch 数(全部训练数据过一遍算 1 个 epoch)
    mini_batch_size : 每个 mini-batch 的样本数
    optimizer : 优化器名字符串, 'sgd'/'momentum'/'nesterov'/'adagrad'/'rmsprpo'/'adam'
    optimizer_param : 传给优化器构造函数的参数字典, 如 {'lr':0.01}
    evaluate_sample_num_per_epoch : 每个 epoch 评估精度时只用前多少个样本
        (None 表示用全部样本; 设小值可让评估变快)
    verbose : 是否打印训练过程(loss/精度)
    """
    def __init__(self, network, x_train, t_train, x_test, t_test,
                 epochs=20, mini_batch_size=100,
                 optimizer='SGD', optimizer_param={'lr':0.01},
                 evaluate_sample_num_per_epoch=None, verbose=True):
        self.network = network            # 要训练的网络
        self.verbose = verbose            # 是否打印训练日志
        self.x_train = x_train            # 训练数据
        self.t_train = t_train            # 训练标签
        self.x_test = x_test              # 测试数据
        self.t_test = t_test              # 测试标签
        self.epochs = epochs              # 训练轮数
        self.batch_size = mini_batch_size # batch 大小, 每步随机抽这么多样本
        self.evaluate_sample_num_per_epoch = evaluate_sample_num_per_epoch  # 每 epoch 精度评估的抽样数

        # optimzer
        # 名字字符串 -> 优化器类的映射, 让优化器可以配置式地选择;
        # **optimizer_param 把 {'lr':0.01} 展开成 SGD(lr=0.01) 这样的关键字参数
        optimizer_class_dict = {'sgd':SGD, 'momentum':Momentum, 'nesterov': Nesterov,
                                'adagrad':AdaGrad, 'rmsprop':RMSprop, 'adam':Adam}
        self.optimizer = optimizer_class_dict[optimizer.lower()](**optimizer_param)

        self.train_size = x_train.shape[0]  # 训练样本总数
        # 每 epoch 的迭代步数 = 总样本数 / batch大小; max(...,1) 防止除出来是0
        self.iter_per_epoch = max(self.train_size / mini_batch_size, 1)
        self.max_iter = int(epochs * self.iter_per_epoch)  # 全程总步数 = 每epoch步数 × epoch数
        self.current_iter = 0   # 当前已执行的步数(计数器)
        self.current_epoch = 0  # 当前已完成的 epoch 数(计数器)

        # 三个历史曲线容器: 画 loss 曲线和精度曲线用
        self.train_loss_list = []
        self.train_acc_list = []
        self.test_acc_list = []

    def train_step(self):
        """执行一步训练: 抽batch -> 反向传播求梯度 -> 优化器更新参数 -> 记录loss -> 到epoch边界就评估精度"""
        # 无放回随机抽 batch_size 个样本的下标, 构成 mini-batch(每次内容都不同, 即SGD的"随机")
        batch_mask = np.random.choice(self.train_size, self.batch_size)
        x_batch = self.x_train[batch_mask]  # 按下标抽出这批样本的输入
        t_batch = self.t_train[batch_mask]  # 及对应标签(必须用同一组下标, x和t才对得上)

        grads = self.network.gradient(x_batch, t_batch)  # 反向传播: 算出所有 W/b 的梯度 {"W1":..., "b1":...}
        self.optimizer.update(self.network.params, grads)  # 优化器按自己的算法原地更新 network.params

        loss = self.network.loss(x_batch, t_batch)  # 更新后重算一次损失(仅用于观察收敛, 不参与更新)
        self.train_loss_list.append(loss)  # 记录下来, 之后画 loss 曲线
        if self.verbose: print("train loss:" + str(loss))  # 可选: 每步打印一次损失

        if self.current_iter % self.iter_per_epoch == 0:  # 步数走到 epoch 边界(每过 iter_per_epoch 步触发一次)
            self.current_epoch += 1  # 完成一个 epoch

            x_train_sample, t_train_sample = self.x_train, self.t_train  # 默认用全部样本评估精度
            x_test_sample, t_test_sample = self.x_test, self.t_test
            if not self.evaluate_sample_num_per_epoch is None:  # 若设置了抽样数, 只取前 t 个样本(评估提速)
                t = self.evaluate_sample_num_per_epoch
                x_train_sample, t_train_sample = self.x_train[:t], self.t_train[:t]
                x_test_sample, t_test_sample = self.x_test[:t], self.t_test[:t]

            train_acc = self.network.accuracy(x_train_sample, t_train_sample)  # 训练集上的识别精度
            test_acc = self.network.accuracy(x_test_sample, t_test_sample)     # 测试集上的识别精度
            self.train_acc_list.append(train_acc)  # 记录, 之后画精度曲线
            self.test_acc_list.append(test_acc)

            if self.verbose: print("=== epoch:" + str(self.current_epoch) + ", train acc:" + str(train_acc) + ", test acc:" + str(test_acc) + " ===")
        self.current_iter += 1  # 步数计数器前进(放在函数末尾, 下一轮的 % 判断才用得上)

    def train(self):
        """跑完整个训练: 执行 max_iter 次 train_step, 最后在测试集上给出最终精度"""
        for i in range(self.max_iter):
            self.train_step()  # 训练主体, 逐步推进

        test_acc = self.network.accuracy(self.x_test, self.t_test)  # 全部测试样本算最终精度

        if self.verbose:
            print("=============== Final Test Accuracy ===============")
            print("test acc:" + str(test_acc))
