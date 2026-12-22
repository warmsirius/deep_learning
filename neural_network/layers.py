"""
使用层实现激活函数，实现backward、forward函数
共同约定:
- forward(x): 正向传播, 算出输出;
- backward(dout): 反向传播, dout 是上游传来的导数 dL/dOut, 返回 dL/dx;
- 层必须保存正向传播时需要的中间值(缓存), 反向传播时才算得动。
"""
import numpy as np

class Relu:
    """
    Relu函数: out = x (x>0), out = 0 (x<=0), 即"负值全部归零"
    Relu导数: 1 (x>0), 0 (x<=0) —— 分段线性, 只有0和1两种导数
    Relu层作用就像电路中的开关一样:
        正向传播时，有电流通过的话，就将开关设为ON；没有电流通过，将开关设为OFF
        反向传播时，开关为ON，电流直接通过；开关为OFF，不会有电流通过
    """
    def __init__(self):
        self.mask = None  # 掩码: 布尔数组, True 的位置是"输入<=0"的元素(开关OFF的位置)

    def forward(self, x):
        """正向传播: x<=0 的位置输出0, 其余原样通过"""
        self.mask = (x <= 0)  # 记录哪些元素<=0, 反向传播时按同一位置"断开"
        out = x.copy()  # 先复制一份(避免原地改坏调用者的数组), 再把<=0处改成0
        out[self.mask] = 0  # 布尔花式索引: mask为True的位置统一置0

        return out

    def backward(self, dout):
        """反向传播: 导数按开关规则流动——
        输入>0(开关ON)的元素, 导数原样通过(乘1); 输入<=0(OFF)的元素, 导数归0"""
        dout[self.mask] = 0  # 把OFF位置的上游导数清零(注意: 会原地修改dout)
        dx = dout  # ON位置原样传递, OFF位置已是0, 整个dout就是dL/dx
        return dx


class Sigmoid:
    """Sigmoid层: out = 1 / (1 + e^(-x)), 把任意实数压到 (0,1) 区间
    导数公式: y' = y * (1 - y) —— 用正向传播的输出就能算导数,
    所以这里缓存的是输出 out, 而不是输入 x
    """
    def __init__(self):
        self.out = None  # 缓存正向传播的输出 y, 反向传播时用它算导数 y*(1-y)

    def forward(self, x):
        """正向传播: 逐元素计算 sigmoid"""
        out = 1 / (1 + np.exp(-x))  # sigmoid 公式, 输出在(0,1)之间
        self.out = out  # 缓存输出, 反向传播要用
        return out

    def backward(self, dout):
        """反向传播: dL/dx = dL/dy * y' = dout * y * (1 - y)
        直观理解: y 接近0或1时导数趋近0(饱和, 梯度传不动), y=0.5时导数最大0.25"""
        dx = dout * self.out * (1.0 - self.out)  # 上游导数 * sigmoid的导数
        return dx


class Affin:
    """Affine层(全连接层): out = x·W + b, 神经网络的"骨架"层
    反向传播要算 3 个导数: dL/dx(传给前一层), dL/dW 和 dL/db(留在本层更新参数用)"""
    def __init__(self, W, b):
        self.W = W  # 权重矩阵, 形状 (输入维, 输出维)
        self.b = b  # 偏置向量, 形状 (输出维,)
        self.x = None  # 缓存正向输入, 反向传播算 dW 要用
        self.dW = None  # 反向传播时算出的 dL/dW, 供梯度下降更新 W
        self.db = None  # 反向传播时算出的 dL/db, 供梯度下降更新 b

    def forward(self, x):
        """正向传播: 仿射变换(矩阵乘法+偏置), x 形状 (batch, 输入维)"""
        self.x = x  # 缓存输入, 反向传播算 dL/dW = x^T·dout 要用
        out = np.dot(x, self.W) + self.b  # x·W: (batch,输入维)×(输入维,输出维), 再加偏置
        return out

    def backward(self, dout):
        """反向传播: dout 是 dL/dOut, 形状 (batch, 输出维)
        链式法则展开矩阵乘法, 三个导数各归各位"""
        dx = np.dot(dout, self.W.T)  # dL/dx = dout·W^T: (batch,输出维)×(输出维,输入维)
        self.dW = np.dot(self.x.T, dout)  # dL/dW = x^T·dout: (输入维,batch)×(batch,输出维)
        self.db = np.sum(dout, axis=0)  # dL/db = 每行导数按batch求和: 偏置是加法, 导数原样累加

        return dx


from activate_function import softmax
from loss_function import cross_entropy_error

class SoftmaxWithLoss:
    """SoftmaxWithLoss层: softmax + 交叉熵合并成一层(最后一层专用)
    合并的意义: 两者的导数合并后恰好是极其简单的 (y - t),
    避免 softmax 的复杂求导, 这就是为什么要这样设计
    注意: forward 要把"正确解标签 t"一起传进来, 反向传播要用"""
    def __init__(self):
        self.loss = None  # 缓存损失值
        self.y = None  # 缓存 softmax 的输出(预测概率)
        self.t = None  # 缓存正确解标签(one-hot)

    def forward(self, x, t):
        """正向传播: x 是前一层的输出, t 是正确解标签(one-hot); 返回损失(标量)"""
        self.t = t  # 缓存标签
        self.y = softmax(x)  # 概率化
        self.loss = cross_entropy_error(self.y, self.t)  # 交叉熵损失
        return self.loss

    def backward(self, dout):
        """反向传播: softmax+交叉熵对输入 a 的联合导数 = (y - t) / batch_size
        直观理解: 预测y和正确解t差多少, 就原样反传多少——
        预测错了的类别差值大(大梯度要修正), 预测对了差值≈0(不用动)"""
        batch_size = self.y.shape[0]  # batch 平均, 保持梯度量级不随batch波动
        dx = (self.y - self.t) / batch_size  # (y - t): 每个样本10个类别各一个差值
        return dx

    

if __name__ == "__main__":
    # 自测: 与手算结果对照
    relu = Relu()
    x = np.array([[1.0, -0.5], [-2.0, 3.0]])
    print(relu.forward(x))   # [[ 1. 0.], [0. 3.]]: 负数全变0
    print(relu.backward(np.ones((2, 2))))  # [[1. 0.], [0. 1.]]: 负数位置梯度断流

    sig = Sigmoid()
    print(sig.forward(np.array([0.0])))   # [0.5]
    # 0.5*(1-0.5)=0.25
    print(sig.backward(np.array([1.0])))  # [0.25]

    # Affin 自测: 用数值微分对照解析反向传播的结果(应基本一致)
    from numerical_gradient import numerical_gradient
    affin = Affin(W=np.random.randn(3, 2), b=np.random.randn(2))
    xa = np.random.randn(4, 3)  # batch=4, 输入3维
    dout = np.ones((4, 2))      # dL/dOut 全1, 相当于对 Out^2/2 求导
    affin.forward(xa)  # 先正向传播, 层内部缓存 x, 反向传播要用
    dx = affin.backward(dout)   # 解析梯度
    f = lambda z: np.sum(np.dot(z, affin.W) + affin.b)  # 目标函数: sum(Out), 其dL/dOut恰好全1
    dx_num = numerical_gradient(f, xa)  # 数值梯度
    print("Affin dx 误差:", np.abs(dx - dx_num).max())  # 应 < 1e-8

    # SoftmaxWithLoss 自测: backward 的 (y-t)/N 应等于损失对 x 的数值梯度
    layer = SoftmaxWithLoss()
    xa = np.random.randn(2, 3)          # 仿射输出 a, batch=2
    t = np.array([[1, 0, 0], [0, 1, 0]])  # one-hot 标签
    layer.forward(xa, t)
    dx = layer.backward(1)
    f = lambda z: layer.forward(z, t)  # 数值微分以"损失"为目标函数
    dx_num = numerical_gradient(f, xa)
    print("SoftmaxWithLoss dx 误差:", np.abs(dx - dx_num).max())  # 应 < 1e-8