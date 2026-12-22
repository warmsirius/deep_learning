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