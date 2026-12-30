from collections import OrderedDict
import pickle
import numpy as np
from layers import Convolution, Pooling, SoftmaxWithLoss, Relu, Affine

class SimpleConvNet:
    """简单的CNN: 一个"卷积-激活-池化"块 + 两层全连接, 鱼书入门结构
    结构与数据流(输入默认 1x28x28 的灰度图):
        输入(1,28,28)
        -> Conv1 卷积(30个5x5滤波器, pad=0, stride=1) -> (30,24,24)
        -> Relu1                                      -> (30,24,24)
        -> Pool1 2x2最大池化(stride=2, 尺寸减半)       -> (30,12,12)
        -> 展平(4320维)
        -> Affine1(4320 -> 100) -> Relu2
        -> Affine2(100 -> 10)   -> SoftmaxWithLoss(分类输出)
    接口与 MultiLayerNet 一致: params 字典 + predict/loss/gradient,
    可直接交给 Trainer 训练

    Parameters
    ----------
    input_dim : 输入的(通道, 高, 宽), MNIST 灰度图为 (1, 28, 28)
    conv_param : 卷积层配置字典(滤波器个数/尺寸/填充/步幅)
    hidden_size : 全连接隐藏层(Affine1)的神经元数
    output_size : 输出类别数(MNIST 为 10)
    weight_init_std : 高斯初始权重的标准差(注意: 没有按 He/Xavier 自适应, 较简单)
    """
    def __init__(self,
                 input_dim=(1, 28, 28),
                 conv_param={"filter_num": 30, "filter_size": 5, "pad": 0, "stride": 1},
                 hidden_size=100, output_size=10, weight_init_std=0.01):
        filter_num = conv_param["filter_num"]    # 滤波器(输出通道)个数
        filter_size = conv_param["filter_size"]  # 滤波器边长(方形的, 高=宽)
        filter_pad = conv_param["pad"]           # 卷积层的填充圈数
        filter_stride = conv_param["stride"]     # 卷积层的滑动步幅
        input_size = input_dim[1]  # 输入图像的高(这里假设高=宽)
        # 逐层推算输出尺寸(形状必须一环扣一环算准, 否则后面 Affine1 形状对不上):
        conv_output_size = (input_size + 2 * filter_pad - filter_size) // filter_stride + 1  # 卷积输出边长: 28 -> 24
        pool_output_size = int(filter_num * (conv_output_size / 2) * (conv_output_size / 2))  # 池化把边长减半后展平: 30*12*12 = 4320
        self.params = {}  # 全部权重/偏置集中存放, 键与各层对应: W1/b1=卷积层, W2/b2/W3/b3=全连接层

        # 权重初始化: 高斯分布 × 标准差; 偏置初始化为 0
        self.params["W1"] = weight_init_std * np.random.randn(filter_num, input_dim[0], filter_size, filter_size)  # 卷积核: (30,1,5,5)
        self.params["b1"] = np.zeros(filter_num)  # 每个输出通道一个偏置

        self.params["W2"] = weight_init_std * np.random.randn(pool_output_size, hidden_size)  # 全连接1: 池化展平维 -> 隐藏层
        self.params["b2"] = np.zeros(hidden_size)

        self.params["W3"] = weight_init_std * np.random.randn(hidden_size, output_size)  # 全连接2: 隐藏层 -> 输出类别
        self.params["b3"] = np.zeros(output_size)

        # 生成必要的层
        self.layers = OrderedDict()  # 有序字典: 注册顺序 = 前向传播顺序, 反向传播倒序即可
        # 注意 stride/pad 用关键字参数传(位置参数第3/4位是 stride/pad, 传 filter_size 会把两者都设成5)
        self.layers["Conv1"] = Convolution(self.params["W1"], self.params["b1"],
                                           stride=filter_stride, pad=filter_pad)
        self.layers["Relu1"] = Relu()  # 卷积后的激活
        self.layers["Pool1"] = Pooling(pool_h=2, pool_w=2, stride=2)  # 2x2池化步幅2: 边长减半

        self.layers["Affine1"] = Affine(self.params["W2"], self.params["b2"])  # 池化展平后接全连接
        self.layers["Relu2"] = Relu()

        self.layers["Affine2"] = Affine(self.params["W3"], self.params["b3"])  # 输出层(打分, softmax 在损失层里)

        # 最后一层: Softmax + 交叉熵合并, 负责把打分变成概率并算损失
        self.last_layer = SoftmaxWithLoss()

    def predict(self, x):
        """前向传播(不含 Softmax): 输入依次穿过注册好的每一层"""
        for layer in self.layers.values():  # 按注册顺序: Conv1 -> Relu1 -> Pool1 -> Affine1 -> Relu2 -> Affine2
            x = layer.forward(x)  # 每层吃进上层输出, 产出自己的输出(流水线)

        return x  # 最终输出打分(logits), 概率化留给损失层

    def loss(self, x, t):
        """求损失: 先前向传播得到打分, 再过 SoftmaxWithLoss 算交叉熵
        x: 输入图像 (N, C, H, W); t: one-hot 标签"""
        y = self.predict(x)          # 打分
        loss = self.last_layer.forward(y, t)  # softmax + 交叉熵(该层同时缓存 y/t 供反向传播)
        return loss

    def accuracy(self, x, t):
        """计算识别精度: 预测类别 == 标签类别的样本占比(0~1)"""
        y = self.predict(x)              # 打分 (N, 10)
        y = np.argmax(y, axis=1)         # 每个样本取打分最大的类别下标
        if t.ndim != 1:                  # 标签是 one-hot 矩阵时也转成类别下标
            t = np.argmax(t, axis=1)

        return np.sum(y == t) / float(x.shape[0])  # 预测==标签的个数 / 样本总数

    def gradient(self, x, t):
        """用误差反向传播法求全部参数的梯度
        x: 输入; t: one-hot 标签(算损失/梯度必需)
        返回 {"W1":..., "b1":..., "W2":..., "b2":..., "W3":..., "b3":...}"""
        self.loss(x, t)  # 先完整跑一遍前向传播: 各层内部会缓存反向传播所需的中间值

        dout = 1  # 反向传播起点: dL/dL = 1
        dout = self.last_layer.backward(dout)  # SoftmaxWithLoss 反推: 直接得到简洁的 (y-t)/N

        layers = list(self.layers.values())  # 取出全部层(有序字典的注册顺序)
        layers.reverse()  # 倒序: 反向传播沿前向的相反方向走(dict_values 没有 reverse 方法, 必须先转 list)
        for layer in layers:
            dout = layer.backward(dout)  # 每层把上游梯度换算成对输入的梯度继续回传; Conv/Affine 层同时把 dW/db 存在自己身上

        gradient = {}  # 从各层身上回收反向传播算好的参数梯度, 键与 self.params 一一对应(优化器按这个字典更新)
        gradient["W1"] = self.layers["Conv1"].dW
        gradient["b1"] = self.layers["Conv1"].db
        gradient["W2"] = self.layers["Affine1"].dW
        gradient["b2"] = self.layers["Affine1"].db
        gradient["W3"] = self.layers["Affine2"].dW
        gradient["b3"] = self.layers["Affine2"].db
        return gradient

    def save_params(self, file_path="params.pkl"):
        """把训练好的参数保存到 pickle 文件(推理时可加载, 不用重新训练)
        file_path: 保存路径, 默认当前目录 params.pkl"""
        params = {}
        for key, val in self.params.items():  # 只保存数值部分(ndarray 可直接 pickle)
            params[key] = val
        with open(file_path, "wb") as f:  # 二进制写模式
            pickle.dump(params, f)

    def load_params(self, file_path="params.pkl"):
        """从 pickle 文件加载参数, 写回 self.params 和各层
        前提: 网络结构与保存时一致(层数/形状相同)"""
        with open(file_path, "rb") as f:  # 二进制读模式
            params = pickle.load(f)

        self.params["W1"] = params["W1"]  # 依次写回参数字典
        self.params["b1"] = params["b1"]
        self.params["W2"] = params["W2"]
        self.params["b2"] = params["b2"]
        self.params["W3"] = params["W3"]
        self.params["b3"] = params["b3"]

        # 各层持有的是 params 里数组的引用, 但为稳妥起见显式写入各层
        self.layers["Conv1"].W = self.params["W1"]   # 卷积层
        self.layers["Conv1"].b = self.params["b1"]
        self.layers["Affine1"].W = self.params["W2"]  # 全连接1
        self.layers["Affine1"].b = self.params["b2"]
        self.layers["Affine2"].W = self.params["W3"]  # 全连接2
        self.layers["Affine2"].b = self.params["b3"]
