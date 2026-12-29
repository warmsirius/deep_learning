# 优化器update统一参数: params, grads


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

import numpy as np

class Momentum:
    """带动量的随机梯度下降(Momentum SGD)
    在 SGD 基础上引入"速度"概念: 更新方向是过去所有梯度的指数加权平均,
    像小球带惯性滚下坡——方向一致的梯度不断加速, 来回震荡的梯度相互抵消
    更新公式:
        v = momentum * v - lr * dL/dW   (速度: 保留一部分旧速度 + 新梯度)
        W = W + v                       (位置: 沿速度前进)
    用法(接口与 SGD 一致, 可互相替换):
        optimizer = Momentum(lr=0.1, momentum=0.9)
        optimizer.update(network.params, grads)
    """
    def __init__(self, lr=0.01, momentum=0):
        """lr: 学习率, 含义同 SGD
        momentum: 动量系数, 通常取 0.9; 表示每步保留多少"旧速度"
        0 等价于普通 SGD; 越接近 1 惯性越强(太大易冲过最小值)"""
        self.lr = lr          # 学习率, 存成实例属性供 update 使用
        self.momentum = momentum  # 旧速度的保留比例, 0~1 之间
        self.v = None         # 速度字典 {"W1": ..., "b1": ...}, 首次 update 时才初始化

    def update(self, params, grads):
        """执行一步参数更新(接口与 SGD.update 相同)
        params: 参数字典, 会被原地修改
        grads:  梯度字典, 键与 params 相同
        """
        if self.v is None:  # 第一次调用时速度还是空的
            self.v = {}     # 为每个参数建一个同形状的全零速度, 之后逐步累积
            for key, val in params.items():
                self.v[key] = np.zeros_like(val)  # 与参数同形状、同类型(dtype)的零数组

        for key in params:  # 遍历每个参数, 逐个更新速度和参数
            # 先更新速度: 新速度 = 动量*旧速度 - 学习率*当前梯度
            # 注意是"减梯度": 梯度指向损失上升最快方向, 速度要沿反方向积累
            self.v[key] = self.momentum * self.v[key] - self.lr * grads[key]
            # 再沿新速度前进: 原地更新(+=), 保证各层持有的引用能看到新值
            params[key] += self.v[key]


class Nesterov:
    """Nesterov 动量(前瞻修正的"系数近似"实现, 采用鱼书速度约定)

    符号约定: v 是速度/位移, 与参数移动方向同向; 梯度 g 指损失增大方向,
    所以速度要朝负梯度修正, 用减号

    前两步与普通 Momentum 完全一样:
        v <- β * v - η * g              (速度: 保留一部分旧速度 + 负梯度修正)
    区别只在参数更新:
        普通 Momentum:  W <- W + v
        这段实现:       W <- W + β² * v - (1 + β) * η * g   (v 是已更新后的 v)

    代入 v = βv_旧 - ηg 展开后, 实际效果等价于:
        W <- W + β³ * v_旧 - (β² + β + 1) * η * g
    对比普通 Momentum 的展开 W <- W + β * v_旧 - η * g (0 < β < 1):
        - 历史动量被削弱: β³ < β
        - 当前梯度被加强: (β² + β + 1)η > η

    直观理解: 标准 Nesterov 是先按惯性走到前瞻点 W + βv, 在那里算梯度, 提前感知前方坡度;
    这段实现没有真的去前瞻点算梯度(梯度仍在 W 处算, 计算流程与普通 Momentum 相同,
    不需要构造临时前瞻参数, 只改参数更新公式), 而是用
    "削弱历史(更不相信旧惯性) + 加强当前(更相信眼前坡度)"的系数调整,
    近似达到"提前修正"的效果

    数值例子: W=10, v_旧=0, g=10, η=0.1, β=0.9
        普通 Momentum: v = 0.9*0 - 0.1*10 = -1,  W = 10 + (-1) = 9
        这段实现:      v = -1,
                       W = 10 + 0.9²*(-1) - (1+0.9)*0.1*10 = 10 - 0.81 - 1.9 = 7.29
        一步走得更远 —— 因为加强了当前梯度修正

    一句话总结:
        速度更新与普通 Momentum 相同(v <- βv - ηg);
        参数更新 W <- W + β²v - (1+β)ηg, 展开后历史动量系数 β→β³(削弱)、
        当前梯度系数 η→(β²+β+1)η(加强), 以此模拟 Nesterov 的前瞻修正效果

    用法(接口与 SGD/Momentum 一致, 可互相替换):
        optimizer = Nesterov(lr=0.1, momentum=0.9)
        optimizer.update(network.params, grads)
    """
    def __init__(self, lr=0.01, momentum=0.9):
        """lr: 学习率 η, 含义同 Momentum
        momentum: 动量系数 β, 通常取 0.9; 表示每步保留多少"旧速度"
        """
        self.lr = lr                    # 学习率 η, 存成实例属性供 update 使用
        self.momentum = momentum        # 动量系数 β (0~1 之间), β³<β<1: β 越大惯性越强
        self.v = None                   # 速度/动量状态字典 {"W1":..., "b1":...}, 首次 update 时才初始化

    def update(self, params, grads):
        """执行一步参数更新(接口与 SGD.update 相同)
        params: 参数字典, 会被原地修改
        grads:  梯度字典, 键与 params 相同
        """
        # 如果 v 还未初始化，则根据 params 的结构创建全零的字典
        if self.v is None:
            self.v = {}
            for key, val in params.items():
                self.v[key] = np.zeros_like(val)  # 与参数同形状、同类型(dtype)的零数组

        # 遍历每一个参数，进行更新
        for key in params.keys():
            # ===== 第1步: 更新速度变量 v —— 与普通 Momentum 完全一样 =====
            self.v[key] *= self.momentum           # v = βv: 旧速度保留 β 比例(历史惯性衰减)
            self.v[key] -= self.lr * grads[key]    # v = βv - ηg: 朝负梯度方向加一点修正

            # ===== 第2步: 更新参数 —— 与普通 Momentum 的区别所在 =====
            # W += β²v: 沿"更新后的 v"只走 β² 比例, 即展开后的历史动量 β³ < β(削弱旧惯性)
            params[key] += self.momentum * self.momentum * self.v[key]
            # W -= (1+β)ηg: 再按当前梯度直接修一大步, 展开后梯度系数 (β²+β+1)η > η(加强当前坡度)
            params[key] -= (1 + self.momentum) * self.lr * grads[key]


class AdaGrad:
    """自适应梯度优化器(Adaptive Gradient)
    在 SGD 基础上给每个参数单独配一个自适应学习率:
    记录该参数历史梯度的平方和 h, 梯度一直很大的参数步长被缩小,
    梯度稀疏(很少出现)的参数步长保持较大——"多动少调, 少动多调"
    更新公式:
        h = h + dL/dW * dL/dW          (累加历史梯度的平方)
        W = W - lr / (sqrt(h) + eps) * dL/dW
    优点: 学习率随训练自动衰减, 省去手动调 lr 的麻烦
    缺点: h 只增不减, 训练后期步长趋近 0, 可能提前停止学习
    用法(接口与 SGD/Momentum 一致, 可互相替换):
        optimizer = AdaGrad(lr=0.1)
        optimizer.update(network.params, grads)
    """
    def __init__(self, lr=0.1):
        """lr: 初始学习率, 含义同 SGD; 实际步长 = lr / sqrt(历史梯度平方和)"""
        self.lr = lr    # 学习率, 存成实例属性供 update 使用
        self.h = None   # 历史梯度平方和字典 {"W1": ..., "b1": ...}, 首次 update 时才初始化

    def update(self, params, grads):
        """执行一步参数更新(接口与 SGD.update 相同)
        params: 参数字典, 会被原地修改
        grads:  梯度字典, 键与 params 相同
        """
        if self.h is None:  # 第一次调用时历史信息还是空的
            self.h = {}     # 为每个参数建一个同形状的零数组, 之后逐步累加
            for key, val in params.items():
                self.h[key] = np.zeros_like(val)  # 与参数同形状、同类型(dtype)的零数组

        for key in params.keys():  # 遍历每个参数, 逐个更新历史和参数
            # 累加历史梯度平方: h 越大说明该参数之前梯度越猛, 步长该越小
            self.h[key] += grads[key] * grads[key]
            # 按自适应步长更新参数: lr 除以 sqrt(h) 实现逐参数缩放,
            # + 1e-7 防止除零(h 全零时 sqrt(h)=0)
            params[key] -= self.lr * grads[key] / (np.sqrt(self.h[key]) + 1e-7)


class RMSprop:
    def __init__(self, lr=0.1, p=0.9):
        self.lr = lr
        self.p = p
        self.h = None

    def update(self, params, grads):
        if self.h is None:
            self.h = {}
            for key, val in params.items():
                self.h[key] = np.zeros_like(val)

        esp=1e-8
        for key in params:
            self.h[key] = self.p * self.h[key] + (1 - self.p) * grads[key] * grads[key]
            params[key] -= self.lr * grads[key] / np.sqrt(self.h[key]+esp)


class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.m = None
        self.v = None
        self.t = 0

    def update(self, params, grads):
        if self.v is None:
            self.m = {}
            self.v = {}
            for key, val in params.items():
                self.m[key] = np.zeros_like(val)
                self.v[key] = np.zeros_like(val)

        # 修正偏差
        self.t += 1
        eps = 1e-8
        for key in params:
             # 一阶矩：梯度 EMA（beta1）
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]

            # 二阶矩：梯度平方 EMA（beta2）
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grads[key] * grads[key])

            # 偏差修正
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)

            # 更新参数：分子一阶，分母二阶开方
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

            # 更新参数
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


        


