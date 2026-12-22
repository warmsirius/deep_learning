"""计算图层的实现: 把复杂运算拆成一层层的"局部计算"
层共通接口: forward(正向传播, 算结果) + backward(反向传播, 算梯度),
这样任意复杂的网络都能组合出来, 且梯度自动从输出一路传回输入。
"""


# 层的实现有2个共通的方法: forward / backward
class MulLayer:
    """乘法层: out = x * y
    乘法层的反向传播规则: 把上游传来的导数 dout 与"对方的正向输入"相乘
    (即 d(x*y)/dx = y, d(x*y)/dy = x), 所以正向传播时必须把 x 和 y 都存起来
    """
    def __init__(self):
        self.x = None  # 保存正向传播时的输入 x, 反向传播要用
        self.y = None  # 保存正向传播时的输入 y, 反向传播要用

    def forward(self, x, y):
        """正向传播: 保存两个输入(反向传播要用), 返回乘积"""
        self.x = x
        self.y = y
        out = x * y  # 乘法层的输出
        return out

    def backward(self, dout):
        """反向传播: dout 是上游传来的导数 dL/dOut
        乘法层求导: 对 x 的偏导是 y, 对 y 的偏导是 x(导数要乘"对方的值")
        返回 (dL/dx, dL/dy), 顺序与 forward 的参数顺序对应"""
        dx = dout * self.y  # dL/dx = dL/dOut * dOut/dx = dout * y
        dy = dout * self.x  # dL/dy = dL/dOut * dOut/dy = dout * x
        return dx, dy


# ---------- 例1: 乘法层——苹果单价 x 个数 x 消费税 ----------
# 正向: 100(单价) * 2(个) = 200, 再 * 1.1(税) = 220 日元
# 反向: 从"价格对最终售价的导数=1"出发, 逐层往回传, 算出 d苹果单价/d个数/d税
apple = 100      # 苹果单价 100 日元
apple_num = 2    # 买 2 个
tax = 1.1        # 消费税 10%

# 层
mul_apple_layer = MulLayer()  # 苹果层: 算 苹果单价*个数
mul_tax_layer = MulLayer()    # 消费税层: 算 小计*税率

# 正向传播: x 和 y 沿数据流方向前进
apple_price = mul_apple_layer.forward(apple, apple_num)  # 200: 单价*个数
price = mul_tax_layer.forward(apple_price, tax)          # 220: 小计*税

print(price)  # 220.00000000000003

# 反向传播: 导数从输出端往回传, 逐层计算对每个输入的偏导
dprice = 1  # 最终输出(售价)处的导数恒为 1(这是反向传播的起点)
dapple_price, dtax = mul_tax_layer.backward(dprice)      # 对小计和对税率的偏导
dapple, dapple_num = mul_apple_layer.backward(dapple_price)  # 对单价和对个数的偏导

print(dapple_price, dapple, dapple_num)  # 1.1  2.2  110
# 解读: 售价对税率的导数1.1(税率涨0.1售价涨11); 对单价2.2(单价涨1售价涨2.2);
#       对个数110(多买1个贵110)——全是"对各自输入"的偏导


# ---------- 例2: 加法层 + 乘法层——买苹果和橘子, 各自计价后相加再乘税 ----------
class AddLayer:
    """加法层: out = x + y
    加法层的反向传播规则: 加法的偏导恒为 1, 所以上游导数 dout 原样传给两个输入
    """
    def forward(self, x, y):
        """正向传播: 加法不需要保存输入(反向传播不用), 直接返回和"""
        out = x + y
        return out

    def backward(self, dout):
        """反向传播: d(x+y)/dx = d(x+y)/dy = 1, 导数原样分流"""
        dx = dout * 1  # 对 x 的偏导 = dout
        dy = dout * 1  # 对 y 的偏导 = dout
        return dx, dy


# 购买橘子和苹果
apple = 100       # 苹果单价
apple_num = 2     # 苹果个数
orange = 150      # 橘子单价
orange_num = 3    # 橘子个数
tax = 1.1         # 消费税

mul_apple_layer = MulLayer()      # 苹果层: 单价*个数
mul_orange_layer = MulLayer()     # 橘子层: 单价*个数
add_total_price_layer = AddLayer()  # 相加层: 苹果小计+橘子小计
mul_tax_layer = MulLayer()        # 消费税层: 合计*税率

# 正向传播: 数据从左到右流过 4 层
apple_price = mul_apple_layer.forward(apple, apple_num)      # 200
orange_price = mul_orange_layer.forward(orange, orange_num)  # 450
total_price = add_total_price_layer.forward(apple_price, orange_price)  # 650
price = mul_tax_layer.forward(total_price, tax)              # 715

# 反向传播: 导数从输出往回传, 在加法层"原样分流", 在乘法层"乘对方的输入"
dprice = 1  # 反向传播起点
dtotal_price, dtax = mul_tax_layer.backward(dprice)          # 对合计的偏导1.1, 对税率的偏导650
dapple_price, dorange_price = add_total_price_layer.backward(dtotal_price)  # 原样分给两条支路
dorange, dorange_num = mul_orange_layer.backward(dorange_price)  # 橘子支路继续回传
dapple, dapple_num = mul_apple_layer.backward(dapple_price)      # 苹果支路继续回传
print(dorange, dorange_num)     # 3.3000000000000003 165
print(dapple, dapple_num)       # 2.2 110
