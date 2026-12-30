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


class Affine:
    """Affine层(全连接层): out = x·W + b, 神经网络的"骨架"层
    反向传播要算 3 个导数: dL/dx(传给前一层), dL/dW 和 dL/db(留在本层更新参数用)"""
    def __init__(self, W, b):
        self.W = W  # 权重矩阵, 形状 (输入维, 输出维)
        self.b = b  # 偏置向量, 形状 (输出维,)
        self.x = None  # 缓存正向输入, 反向传播算 dW 要用
        self.dW = None  # 反向传播时算出的 dL/dW, 供梯度下降更新 W
        self.db = None  # 反向传播时算出的 dL/db, 供梯度下降更新 b

    def forward(self, x):
        """正向传播: 仿射变换(矩阵乘法+偏置)
        x: 2 维 (batch, 输入维) 或 4 维 (batch, C, H, W)——
        CNN 中池化输出是 4 维, 这里统一展平成 2 维再乘 W(鱼书第7章 CNN 版写法)"""
        self.original_x_shape = x.shape  # 记住原始形状(4维时), backward 还原 dx 用
        x = x.reshape(x.shape[0], -1)    # (N,C,H,W) -> (N, C*H*W); 2 维输入此步无变化
        self.x = x  # 缓存(展平后的)输入, 反向传播算 dL/dW = x^T·dout 要用
        out = np.dot(x, self.W) + self.b  # x·W: (batch,输入维)×(输入维,输出维), 再加偏置
        return out

    def backward(self, dout):
        """反向传播: dout 是 dL/dOut, 形状 (batch, 输出维)
        链式法则展开矩阵乘法, 三个导数各归各位"""
        dx = np.dot(dout, self.W.T)  # dL/dx = dout·W^T: (batch,输出维)×(输出维,输入维)
        self.dW = np.dot(self.x.T, dout)  # dL/dW = x^T·dout: (输入维,batch)×(batch,输出维)
        self.db = np.sum(dout, axis=0)  # dL/db = 每行导数按batch求和: 偏置是加法, 导数原样累加

        dx = dx.reshape(*self.original_x_shape)  # 还原成 forward 时输入的形状(4维时展回 (N,C,H,W))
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


class BatchNormalization:
    """
    Batch Normalization
    论文: http://arxiv.org/abs/1502.03167

    前向:
        train_flg=True  -> 用当前 mini-batch 的均值/方差归一化，并更新滑动平均统计量
        train_flg=False -> 用训练阶段积累的 running_mean/running_var 归一化
    后向:
        需要把 gamma/beta 的梯度保存到 self.dgamma/self.dbeta，供优化器更新
    """

    def __init__(self, gamma, beta, momentum=0.9, running_mean=None, running_var=None):
        # 可学习的缩放、平移参数，形状 (D,)
        self.gamma = gamma
        self.beta = beta

        # 滑动平均的惯性系数：保留 momentum 比例的旧统计量
        # running = momentum * old + (1 - momentum) * new
        self.momentum = momentum

        # 记录输入形状：Conv 层是 4 维 (N,C,H,W)，全连接层是 2 维 (N,D)
        self.input_shape = None

        # 推理阶段使用的全局均值/方差；初始为 None，第一次 forward 时自动初始化
        self.running_mean = running_mean
        self.running_var = running_var

        # 反向传播需要的缓存
        self.batch_size = None   # N
        self.xc = None           # 中心化后的 x，形状 (N,D)
        self.xn = None           # 归一化后的 x，形状 (N,D)
        self.std = None          # 标准差，形状 (D,)
        self.dgamma = None       # gamma 的梯度，形状 (D,)
        self.dbeta = None        # beta 的梯度，形状 (D,)

    def forward(self, x, train_flg=True):
        # 保存原始形状，方便最后还原
        self.input_shape = x.shape

        # 非 2 维输入（如卷积层的 (N,C,H,W)）先展平成 (N, C*H*W)
        if x.ndim != 2:
            N, C, H, W = x.shape
            x = x.reshape(N, -1)

        out = self.__forward(x, train_flg)

        # 还原成原始形状返回
        return out.reshape(*self.input_shape)

    def __forward(self, x, train_flg):
        # 第一次调用时初始化 running 统计量
        if self.running_mean is None:
            N, D = x.shape
            self.running_mean = np.zeros(D)
            self.running_var = np.zeros(D)

        if train_flg:
            # ===== 训练模式：用当前 batch 统计量 =====
            # 每个特征沿 batch 维求均值，形状 (D,)
            mu = x.mean(axis=0)

            # 中心化
            xc = x - mu

            # 方差：除以 N（BatchNorm 的标准做法，不是 N-1）
            var = np.mean(xc ** 2, axis=0)

            # 标准差，加 eps 防止除零
            # 10e-7 实际等于 1e-6
            std = np.sqrt(var + 10e-7)

            # 归一化
            xn = xc / std

            # 缓存反向传播要用的量
            self.batch_size = x.shape[0]
            self.xc = xc
            self.xn = xn
            self.std = std

            # 更新滑动平均统计量（供推理阶段使用）
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        else:
            # ===== 推理模式：用训练阶段积累的 running 统计量 =====
            xc = x - self.running_mean
            xn = xc / np.sqrt(self.running_var + 10e-7)

        # 缩放 + 平移，让网络恢复表达能力
        out = self.gamma * xn + self.beta
        return out

    def backward(self, dout):
        # 与 forward 对称：非 2 维梯度先展平
        if dout.ndim != 2:
            N, C, H, W = dout.shape
            dout = dout.reshape(N, -1)

        dx = self.__backward(dout)

        # 还原成输入形状
        dx = dx.reshape(*self.input_shape)
        return dx

    def __backward(self, dout):
        # ===== 1. gamma / beta 的梯度 =====
        # out = gamma * xn + beta
        # beta 是加法，梯度沿 batch 求和
        dbeta = dout.sum(axis=0)

        # gamma 乘在 xn 上，梯度为 xn * dout 再沿 batch 求和
        dgamma = np.sum(self.xn * dout, axis=0)

        # ===== 2. 从 out 反传到 xn =====
        # dxn = gamma * dout
        dxn = self.gamma * dout

        # ===== 3. 从 xn 反传到 xc 和 std =====
        # xn = xc / std
        # 直接路径：dxc = dxn / std
        dxc = dxn / self.std

        # 通过 std 的路径：std = sqrt(var + eps)
        # dstd = -sum(dxn * xc / std^2, axis=0)
        dstd = -np.sum((dxn * self.xc) / (self.std * self.std), axis=0)

        # std = sqrt(var + eps)  ->  dvar = 0.5 * dstd / std
        dvar = 0.5 * dstd / self.std

        # var = mean(xc^2)  ->  dvar 对 xc 的贡献
        # 系数 2/N 来自求导：d(mean(xc^2))/d(xc) = 2*xc/N
        dxc += (2.0 / self.batch_size) * self.xc * dvar

        # ===== 4. 从 xc = x - mu 反传到 x =====
        # 关键：mu 是所有样本共享的标量（每个特征一个），
        # 所以 mu 的梯度要把所有样本的 dxc 沿 batch 维加起来
        #
        # ∂L/∂mu = Σ_i dxc_i * (∂xc_i/∂mu) = -Σ_i dxc_i
        # 代码里 dmu 存的是 Σ_i dxc_i（差一个负号，下一步会用到）
        dmu = np.sum(dxc, axis=0)

        # x_i 的梯度有两条路径：
        #   路径1: x_i -> xc_i            贡献 dxc_i
        #   路径2: x_i -> mu -> 所有 xc_j  贡献 (∂L/∂mu) * (1/N) = -dmu/N
        # 合起来: dx_i = dxc_i - dmu/N
        #
        # 直观理解：减去所有样本 dxc 的均值，
        # 因为 xc = x - mean(x) 对"整体平移"不敏感。
        dx = dxc - dmu / self.batch_size

        # 保存参数梯度，供优化器更新 gamma/beta
        self.dgamma = dgamma
        self.dbeta = dbeta

        return dx


class Dropout:
    """Dropout层: 训练时随机"丢弃"一部分神经元, 抑制过拟合
    机制: 每次前向传播按概率 dropout_ratio 独立决定每个元素是否置0,
    剩下的元素乘 1/(1-dropout_ratio) 放大, 保持总体期望不变(即 inverted dropout 写法)
    为什么能抗过拟合: 网络不能依赖某个特定神经元, 相当于同时训练大量"稀疏子网络"
    注意: 推理时(train_flg=False)什么都不做, 直接原样输出
    """
    def __init__(self, dropout_ratio=0.5):
        """dropout_ratio: 丢弃概率, 0.5 表示每个元素有一半概率被置0(常用值)"""
        self.dropout_ratio = dropout_ratio  # 存成实例属性, 每次 forward 都要用
        self.mask = None  # 布尔掩码(True=保留, False=被丢弃), forward 生成、backward 复用

    def forward(self, x, train_flg=True):
        """正向传播: 训练时随机丢弃+等比例放大; 推理时原样通过
        train_flg: 训练/推理开关——Dropout 只在训练时生效"""
        if train_flg:
            # 生成 0~1 均匀分布的随机矩阵, 与 x 同形状;
            # 大于 dropout_ratio 的位置记 True(保留), 其余 False(丢弃)
            self.mask = np.random.rand(*x.shape) > self.dropout_ratio
            # 保留位置: 值 × 1/(1-dropout_ratio) 放大, 让"期望"和输入一致
            # (一半元素被乘 2, 期望才不变); mask 布尔数组参与乘法时 False 按 0 算
            out = self.mask * x * 1.0 / (1 - self.dropout_ratio)
        else:
            out = x  # 推理阶段: 已无随机性, 直接输出(mask 保留着最近一次训练时的值, 但不再使用)
        return out

    def backward(self, dout):
        """反向传播: 被丢弃的位置梯度为0(信号本来就没通过), 保留位置原样通过(放大系数不参与求导)"""
        # mask 是 forward 时生成的同一张掩码: 没被丢的元素导数是 1,
        # 所以 dL/dx = dout 乘上 0/1 掩码即可; *1/(1-r) 是常数, 对 x 求导不变
        return self.mask * dout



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


from util import im2col, col2im

class Convolution:
    """卷积层: 用滑动窗口在图像上提取局部特征, 是 CNN 的核心层
    实现: 不真的做滑动卷积, 而是 im2col 把所有窗口数据展开成 2 维矩阵,
    卷积运算退化为一次矩阵乘法 col·col_W, 快且代码简单
    输出形状: (N, FN, out_h, out_w); 权重 W 形状 (FN, C, FH, FW)

    反向传播的三份梯度(与 Affine 层同构, 只是"行"对应窗口位置):
        dW = col^T · dout   (每个窗口的输入 × 该窗口的输出梯度, 累加成滤波器梯度)
        db = dout 按窗口位置求和
        dx = col2im(dout · col_W^T)  (把矩阵梯度摊回原图, 重叠处累加)
    """
    def __init__(self, W, b, stride=1, pad=0):
        self.W = W          # 滤波器(卷积核), 形状 (输出通道FN, 输入通道C, 核高FH, 核宽FW)
        self.b = b          # 偏置, 形状 (FN,), 每个输出通道一个
        self.stride = stride  # 步幅: 滤波器每次滑动几个像素
        self.pad = pad      # 填充: 输入四周补 0 的圈数(控制输出尺寸/边缘信息)

        # 中间数据(反向传播要用的缓存)
        self.x = None      # 正向的输入 x, col2im 还原 dx 时需要它的形状
        self.col = None    # im2col 展开的输入 (N*OH*OW, C*FH*FW), 算 dW 要用
        self.col_W = None  # W 展开转置后的 2 维矩阵, 算 dx(dout·col_W^T) 要用

        # 权重和偏置参数的梯度
        self.dW = None     # dL/dW, 形状与 W 相同, 供优化器更新
        self.db = None     # dL/db, 形状与 b 相同

    def forward(self, x):
        """正向传播: im2col 展开 -> 矩阵乘法 -> 还原成 4 维输出
        x: 输入, 形状 (N样本数, C输入通道, H高, W宽)"""
        FN, C, FH, FW = self.W.shape  # 滤波器的: 输出通道数/输入通道数/核高/核宽
        N, C, H, W = x.shape          # 输入的: 样本数/通道数/高/宽
        out_h = 1 + int((H + 2*self.pad - FH) / self.stride)  # 输出高: 标准卷积尺寸公式
        out_w = 1 + int((W + 2*self.pad - FW) / self.stride)  # 输出宽: 同上

        col = im2col(x, FH, FW, self.stride, self.pad)  # 展开: (N*out_h*out_w, C*FH*FW), 每行=一个窗口位置的输入
        col_W = self.W.reshape(FN, -1).T  # 滤波器也展开成 2 维: (FN, C*FH*FW) -> 转置 (C*FH*FW, FN), 与 col 的行对齐

        out = np.dot(col, col_W) + self.b  # 卷积 = 矩阵乘法: (N*OH*OW, C*FH*FW)×(C*FH*FW, FN) + 偏置广播
        out = out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)  # 行序是(H,W,通道), 还原成 (N,FN,out_h,out_w) 的通道优先布局

        self.x = x        # 缓存输入(col2im 需要)
        self.col = col    # 缓存展开输入(算 dW 需要)
        self.col_W = col_W  # 缓存展开权重(算 dx 需要)

        return out

    def backward(self, dout):
        """反向传播: dout 是 dL/dOut, 形状 (N, FN, out_h, out_w)
        数学结构与 Affine 的反向传播完全一样(x=col, W=col_W), 直接套用"""
        FN, C, FH, FW = self.W.shape
        dout = dout.transpose(0,2,3,1).reshape(-1, FN)  # 先变回 (N,OH,OW,FN) 再拉平: (N*OH*OW, FN), 行=窗口位置, 列=输出通道

        self.db = np.sum(dout, axis=0)  # dL/db: 偏置加在每个窗口的输出上, 梯度按所有窗口位置求和
        self.dW = np.dot(self.col.T, dout)  # dL/dW = col^T·dout: (C*FH*FW, FN), 每个滤波器元素 = 它在各窗口的输入 × 对应输出梯度 的累加
        self.dW = self.dW.transpose(1, 0).reshape(FN, C, FH, FW)  # 转成 (FN, C*FH*FW) 再还原成滤波器的 4 维形状

        dcol = np.dot(dout, self.col_W.T)  # dL/dcol = dout·col_W^T: (N*OH*OW, C*FH*FW), 反向传播到"每个窗口的输入"
        dx = col2im(dcol, self.x.shape, FH, FW, self.stride, self.pad)  # col2im 摊回原图: 重叠窗口的梯度自动累加(+=), 得 dL/dx

        return dx


class Pooling:
    """最大池化层(Max Pooling): 在每个池化窗口里只保留最大值
    作用: 缩小空间尺寸(H,W)、让特征对微小平移不敏感、减少计算量
    实现: 复用 im2col! 把每个池化窗口的数据拉成一行 (pool_h*pool_w,),
    每行取 max 就是池化输出——巧妙的复用, 不用写滑动窗口逻辑
    反向传播: max 是".argmax 选一个"的操作, 梯度只流向被选中的那个最大值位置
    """
    def __init__(self, pool_h, pool_w, stride=1, pad=0):
        self.pool_h = pool_h  # 池化窗口高(如 2x2 池化取 2)
        self.pool_w = pool_w  # 池化窗口宽
        self.stride = stride  # 步幅(通常等于池化窗口大小, 即窗口不重叠)
        self.pad = pad        # 填充(池化一般不用, 默认 0)

        self.x = None       # 正向的输入(col2im 还原 dx 需要)
        self.arg_max = None  # 每个窗口最大值的列下标, 反向传播时用它在窗口内"定位"最大值

    def forward(self, x):
        """正向传播: 展开成窗口行 -> 每行取 max -> 还原 4 维
        x: 输入, 形状 (N, C, H, W)"""
        N, C, H, W = x.shape
        out_h = int(1 + (H - self.pool_h) / self.stride)  # 输出高(池化通常无 pad, 公式少 2*pad 项)
        out_w = int(1 + (W - self.pool_w) / self.stride)  # 输出宽

        col = im2col(x, self.pool_h, self.pool_w, self.stride, self.pad)  # 展开: (N*OH*OW, C*PH*PW)——注意通道混在行里
        col = col.reshape(-1, self.pool_h*self.pool_w)  # 再折叠通道: 每行=一个(通道,窗口位置)的池化窗口, 共 N*C*OH*OW 行

        arg_max = np.argmax(col, axis=1)  # 每行(每个池化窗口)最大值的下标(0~PH*PW-1), 反向传播要"定位"它
        out = np.max(col, axis=1)         # 每行取最大值: 这就是 max pooling 本体
        out = out.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)  # 行序是(N,OH,OW,C), 还原成 (N,C,OH,OW) 通道优先

        self.x = x          # 缓存输入
        self.arg_max = arg_max  # 缓存最大值位置

        return out

    def backward(self, dout):
        """反向传播: 梯度只流回每个窗口的"最大值"位置, 窗口内其余位置梯度为0
        (max 相当于从 PH*PW 个输入里选 1 个, 被选者导数1, 其余导数0)
        dout: dL/dOut, 形状 (N, C, out_h, out_w)"""
        dout = dout.transpose(0, 2, 3, 1)  # (N,C,OH,OW) -> (N,OH,OW,C), 对齐 forward 中间数据的行序

        pool_size = self.pool_h * self.pool_w  # 每个窗口内的元素个数
        dmax = np.zeros((dout.size, pool_size))  # 画布: dout 展平后的每个元素 对应 一行窗口(先全 0)
        # 把每个窗口的上游梯度放到"最大值所在的列": arg_max 是 forward 缓存的行内下标
        dmax[np.arange(self.arg_max.size), self.arg_max.flatten()] = dout.flatten()
        dmax = dmax.reshape(dout.shape + (pool_size,))  # 每行还原成 (OH,OW,C,PH*PW): 梯度在窗口内的分布(只有 max 处非0)

        dcol = dmax.reshape(dmax.shape[0] * dmax.shape[1] * dmax.shape[2], -1)  # 拉平成 col2im 要的 2 维 (N*OH*OW, C*PH*PW)
        dx = col2im(dcol, self.x.shape, self.pool_h, self.pool_w, self.stride, self.pad)  # 摊回原图(池化窗口通常不重叠, 但 += 也兼容重叠情形)

        return dx