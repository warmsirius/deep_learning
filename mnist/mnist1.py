import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # 相对脚本定位，与运行目录无关
from dataset.mnist import load_mnist


# 第一次调用会花费几分钟下载...
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=True, normalize=False)

# 输出各个数据形状
print(x_train.shape)
print(t_train.shape)
print(x_test.shape)
print(t_test.shape)



