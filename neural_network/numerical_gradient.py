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
