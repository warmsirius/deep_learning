"""数值梯度: 用微小差分近似损失函数对参数的梯度
中心差分: (f(x+h) - f(x-h)) / (2h), 误差 O(h^2), 比单侧差分更精确。
对任意维度的 ndarray(1维向量、2维矩阵、多维张量)都适用:
用 np.nditer 遍历每个元素, 求该元素方向的偏导, 输出与 x 同形状的梯度数组。

三个函数从简单到通用:
- numerical_diff:         一元函数 f(x) 在点 x 处的导数(返回标量);
- numerical_gradient_one_dim: 一维向量参数的梯度(教学版, 只能处理向量);
- numerical_gradient:     通用版, 1维/2维/多维参数都能求, 推荐用这个。

负梯度方向：梯度法中变量的更新方向。
w0' = w0 - n * 梯度
"""
import numpy as np

from activate_function import softmax  # 输出层: 把加权和转成概率分布
from loss_function import cross_entropy_error  # 损失: 衡量预测与正确解的差距


# 1. 中心差分: 一元函数 f(x) 在点 x 处的导数
def numerical_diff(f, x):
    """f: 接收标量返回标量的一元函数; x: 求导的点(标量)
    返回 f'(x) 的近似值(标量)"""
    h = 1e-4  # 差分步长: 太大会截断误差, 太小会浮点舍入误差, 1e-4 是折中
    # 中心差分: (f(x+h) - f(x-h)) / 2h, 比 (f(x+h)-f(x))/h 精度高
    # 注意整个分母要加括号: 若写成 / 2 * h 会变成"除以2再乘h", 结果完全错误
    return (f(x + h) - f(x - h)) / (2 * h)


# 2. 一维 np 向量参数求梯度(教学版, 帮助理解逐元素差分的思路)
def numerical_gradient_one_dim(f, x):
    """f: 接收向量返回标量的函数(如损失函数); x: 一维 float ndarray
    返回与 x 同形状的梯度数组, grad[idx] 是 ∂f/∂x_idx"""
    h = 1e-4
    # 初始化梯度数组: 与 x 同形状, 初始全 0
    grad = np.zeros_like(x)

    # 思路: 逐个元素求偏导——
    # 对第 idx 个元素, 单独把它挪到 x+h 和 x-h, 其余元素保持原值,
    # 用两次函数值做中心差分, 就是该元素方向上的偏导数
    for idx in range(x.size):
        tmp_val = x[idx]  # 先保存原值, 差分完要还原

        # f(x+h): 第 idx 个元素加 h, 其余不变
        x[idx] = tmp_val + h
        fxh1 = f(x)

        # f(x-h): 第 idx 个元素减 h, 其余不变
        x[idx] = tmp_val - h
        fxh2 = f(x)

        # 中心差分: (f(x+h) - f(x-h)) / 2h
        # 分母 (2*h) 必须加括号, 符号必须是 fxh1 在前(fxh2 在前梯度会反号)
        grad[idx] = (fxh1 - fxh2) / (2 * h)

        x[idx] = tmp_val  # 还原原值, 保证下一个元素的计算不受污染

    return grad


# 3. 二维及多维 np 参数求梯度(通用版, 权重矩阵 W 直接可用)
def numerical_gradient(f, x):
    """f: 接收 ndarray 返回标量的函数(如损失函数); x: 任意维度的 float ndarray
    返回与 x 同形状的梯度数组(2维时就是 ∂f/∂W 矩阵)"""
    h = 1e-4  # 差分步长: 太大会截断误差, 太小会浮点舍入误差
    grad = np.zeros_like(x)  # 保持形状和 dtype, 逐元素存放偏导

    # np.nditer 是 numpy 的通用迭代器, flags=['multi_index'] 让它
    # 在遍历每个元素值的同时, 记住该元素在各维度上的下标(如 2维时为 (i, j)),
    # 这样一版代码就能处理任意维度的数组, 不用为每种形状单独写循环
    it = np.nditer(x, flags=['multi_index'])
    while not it.finished:  # 没遍历完所有元素就一直循环
        idx = it.multi_index  # 当前元素的多维下标元组, 如 2维时为 (i, j)
        tmp_val = x[idx]  # 保存原值

        # f(x+h): 让第 idx 个元素增大 h, 其余不变, 求 f 的值
        x[idx] = tmp_val + h
        fxh1 = f(x)

        # f(x-h): 让第 idx 个元素减小 h, 其余不变, 求 f 的值
        x[idx] = tmp_val - h
        fxh2 = f(x)

        # 中心差分近似: 该元素方向上的偏导数 (分母整体是 2h, 括号不能省)
        grad[idx] = (fxh1 - fxh2) / (2 * h)

        x[idx] = tmp_val  # 还原原值, 保证后续元素计算不受影响
        it.iternext()  # 迭代器前进到下一个元素

    return grad


# 4. 梯度下降法: 沿负梯度方向反复更新参数, 一步步走向函数最小值
# 更新公式: x_new = x - lr * grad  (grad 是梯度, lr 是学习率)
# 原理: 梯度指向函数值增最快的方向, 所以反方向(负梯度)走, 函数值就会下降;
def numerical_gradient_descent(f, init_x, lr=0.01, step_num=100):
    """梯度下降: 从初始点 init_x 出发, 沿数值梯度的反方向更新 step_num 次
    f:       接收 ndarray 返回标量的函数(通常是损失函数);
    init_x:  参数初始值(ndarray), 会原地更新;
    lr:      学习率(learning rate), 每次沿负梯度走多远;
             太大 -> 会发散(越过最小值来回震荡), 太小 -> 收敛太慢/停半路;
    step_num: 更新次数(步数);
    返回: 走完 step_num 步后的参数值, 理想情况下接近 f 的最小值点。
    """
    x = init_x  # x 是当前参数位置, 之后每一步都在它上面更新

    for i in range(step_num):  # 反复迭代 step_num 次
        # 用数值梯度求当前点的梯度(通用版, 任意维度参数都行)
        grad = numerical_gradient(f, x)
        # 沿负梯度方向更新: 减号即"朝梯度反方向走 lr 那么远"
        # 注意 - 是逐元素的, 形状与 x 相同的 grad 直接参与运算
        x -= lr * grad

    return x


# 5. SimpleNet: 最小神经网络示例(1层, 输入2维 -> 输出3维), 用于演示
# "用数值梯度求网络权重的梯度"—— 这是误差反向传播出现之前的标准做法
class SimpleNet:
    """简单网络: 只有权重 W 一个参数, predict 用 softmax 输出概率, loss 计算交叉熵"""

    def __init__(self):
        # 用高斯分布(均值0, 方差1)随机初始化权重矩阵, 形状 (2, 3):
        # 输入向量是2维, 输出3个神经元 -> W 必须是 2x3
        self.W = np.random.randn(2, 3)

    def predict(self, x):
        # 仿射变换: 输入向量 x(形状(2,)) 与 W(2x3) 点积, 得到 3 个神经元的加权和
        return np.dot(x, self.W)

    def loss(self, x, t):
        """损失: x 是输入, t 是正确解标签(one-hot 向量); 返回交叉熵损失(标量)"""
        z = self.predict(x)  # 前向传播: 算出输出层的加权和
        y = softmax(z)  # softmax 把加权和转成和为1的概率分布
        # 交叉熵: y 与正确解 t(one-hot)比较, 越接近正确答案损失越小
        return cross_entropy_error(y, t)


if __name__ == "__main__":
    # 自测: 对二次函数 f(x) = x^2 的和, 解析梯度为 2*x, 数值结果应与其一致
    def f(x):
        return np.sum(x ** 2)

    # 1维向量: 梯度应为 [2, 4, 6]
    x1 = np.array([1.0, 2.0, 3.0])
    print(numerical_gradient(f, x1))  # 约 [2. 4. 6.]

    # 2维矩阵: 梯度应为 [[2, 4], [6, 8]]
    x2 = np.array([[1.0, 2.0], [3.0, 4.0]])
    print(numerical_gradient(f, x2))  # 约 [[2. 4.], [6. 8.]]

    # 教学版与通用版结果应一致
    print(numerical_gradient_one_dim(f, x1))  # 约 [2. 4. 6.]

    # 梯度下降自测: f 的最小值点在原点, 从 (3,4) 出发应走回 (0,0) 附近
    init_x = np.array([3.0, 4.0])  # 初始点
    print(numerical_gradient_descent(f, init_x, lr=0.1, step_num=100))
    # 期望输出约 [6e-10, 8e-10], 即足够接近最小值点 [0. 0.]

    # SimpleNet 自测: 求损失对整个权重矩阵 W 的数值梯度
    net = SimpleNet()  # 建网(权重是随机的)
    x = np.array([0.6, 0.9])  # 输入向量(2维)
    t = np.array([0, 0, 1])  # 正确解标签(one-hot: 第3类是正确答案)

    # 损失对 W 的梯度: 定义"接收 W 返回损失"的函数, 交给数值梯度
    # 参数是 W 而不是 x —— 梯度计算和网络结构无关, 数值梯度都一样能用
    def loss_W(W):
        return net.loss(x, t)

    dW = numerical_gradient(loss_W, net.W)
    print("W:\n", net.W)
    print("损失:", net.loss(x, t))
    print("dW:\n", dW)  # 与 W 同形状的 2x3 矩阵, 每个元素是 ∂loss/∂W_ij
