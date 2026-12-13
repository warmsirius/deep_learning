# 标准的 MNIST 下载/加载器（《深度学习入门》book 配套 dataset/mnist.py）
# 数据源: ossci-datasets S3 镜像（yann.lecun.com 已失效）

# ---------- 导入依赖 ----------
import gzip          # 解压 .gz 格式的 MNIST 原始文件
import os            # 环境变量等（本文件未直接用到 os，保留以便扩展）
import pickle        # 把解析好的数据集打包成 .pkl 文件 / 读回
import ssl           # 构建 HTTPS 证书上下文
import urllib.request  # 通过 HTTP(S) 下载数据文件
from pathlib import Path  # 面向对象的路径操作（Path / 拼接 / exists）

import numpy as np   # 数值计算，解析字节流、reshape 数组全靠它

# ---------- HTTPS 证书处理 ----------
try:
    import certifi   # certifi 自带 CA 证书包
    # python.org 安装的 Python 缺系统 CA 证书会报 CERTIFICATE_VERIFY_FAILED，
    # 这里指定用 certifi 的证书链来验证服务器证书
    _ssl_ctx = ssl.create_default_context(cafile=certifi.where())
except ImportError:  # 没装 certifi 时退回默认行为（用系统证书）
    _ssl_ctx = ssl.create_default_context()

# 带证书上下文的下载器，后面所有下载都通过它发出
_opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=_ssl_ctx))

# ---------- 下载源与文件名映射 ----------
url_base = "https://ossci-datasets.s3.amazonaws.com/mnist/"  # MNIST 数据镜像地址
key_file = {
    "train_img": "train-images-idx3-ubyte.gz",   # 训练图像 (60000 张)
    "train_label": "train-labels-idx1-ubyte.gz", # 训练标签 (60000 个)
    "test_img": "t10k-images-idx3-ubyte.gz",     # 测试图像 (10000 张)
    "test_label": "t10k-labels-idx1-ubyte.gz",   # 测试标签 (10000 个)
}

# ---------- 路径与常量 ----------
dataset_dir = Path(__file__).resolve().parent  # 本文件所在目录 mnist/dataset/，数据都放这
save_file = dataset_dir / "mnist.pkl"          # 解析后的数据集缓存文件

train_num = 60000           # 训练样本数
test_num = 10000            # 测试样本数
img_dim = (1, 28, 28)       # 图像维度（通道, 高, 宽）
img_size = 784              # 展平后每张图的像素数 = 28 × 28


def _download(filename):
    """下载单个文件到 dataset_dir，已存在则跳过（幂等）"""
    filepath = dataset_dir / filename      # 目标保存路径
    if filepath.exists():                  # 已经下载过 → 不重复下载
        return
    print(f"Downloading {filename} ...")
    # _opener.open 发 HTTPS 请求；同时打开本地文件准备写入（wb = 二进制写）
    with _opener.open(url_base + filename) as resp, open(filepath, "wb") as f:
        f.write(resp.read())               # 把网络响应内容整体写入磁盘
    print("Done.")


def download_mnist():
    """下载 key_file 里列出的全部 4 个文件"""
    for v in key_file.values():            # 遍历 4 个文件名
        _download(v)                       # 逐个下载（已存在会自动跳过）


def _load_label(filename):
    """从标签文件读出所有标签，返回形状 (N,) 的数组"""
    filepath = dataset_dir / filename      # 标签文件路径
    with gzip.open(filepath, "rb") as f:   # 打开 gzip 文件边解压边读（rb = 二进制读）
        # frombuffer 把字节流解析为 uint8 数组；offset=8 跳过文件头
        #（前 8 字节 = magic number + 样本数，不是数据）
        # maginc number: “魔法数字”就是文件开头的身份标识，用来证明“这个文件确实是 IDX 格式的 MNIST 文件”。类似 PNG 文件开头固定是 89 50 4E 47（正好是"PNG"的 ASCII）。
        # IDX 文件的头部由若干个“32 位大端整数”组成，每个整数占 4 字节。offset = 头部整数个数 × 4。
        # 标签文件头部是 2 个整数，所以 2 × 4 = 8 字节：
        # 00 00 08 01   ← 整数1: magic number
        # 00 00 ea 60   ← 整数2: 样本数
        # 05 00 04 ...  ← 从这里开始才是标签数据 → offset=8
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    return labels


def _load_img(filename):
    """从图像文件读出所有图像，返回形状 (N, 784) 的数组"""
    filepath = dataset_dir / filename      # 图像文件路径
    # gzip.open()是“流式解压”，读多少解多少，不需要把整个解压结果先写盘。
    # py3.x READ_BUFFER_SIZE=128KB，gzip模块内部使用READ_BUFFER_SIZE常量
    with gzip.open(filepath, "rb") as f:   # 解压读取
        # offset=16 跳过文件头（前 16 字节 = magic + 样本数 + 行数28 + 列数28）
        # maginc number: “魔法数字”就是文件开头的身份标识，用来证明“这个文件确实是 IDX 格式的 MNIST 文件”。类似 PNG 文件开头固定是 89 50 4E 47（正好是"PNG"的 ASCII）。
        # 图像文件头部是 4 个整数，所以 4 × 4 = 16 字节：
        # 00 00 08 03   ← 整数1: magic number
        # 00 00 ea 60   ← 整数2: 样本数 60000
        # 00 00 00 1c   ← 整数3: 行数 28（0x1c = 28）
        # 00 00 00 1c   ← 整数4: 列数 28
        # xx xx xx ...  ← 从这里开始才是像素数据 → offset=16
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    data = data.reshape(-1, img_size)      # 一维像素流切成 (N, 784)，每行一张图
    return data # (60000, 784)


def _convert_numpy():
    """把 4 个原始文件全部解析成 numpy 数组，组成一个字典"""
    dataset = {}                                        # 空字典收集结果
    dataset["train_img"] = _load_img(key_file["train_img"])     # (60000, 784)
    dataset["train_label"] = _load_label(key_file["train_label"])  # (60000,)
    dataset["test_img"] = _load_img(key_file["test_img"])       # (10000, 784)
    dataset["test_label"] = _load_label(key_file["test_label"]) # (10000,)
    return dataset


def init_mnist():
    """首次初始化：下载 → 解析 → 存 pickle 缓存"""
    download_mnist()                       # 第 1 步：下载 4 个 .gz（已有则跳过）
    dataset = _convert_numpy()             # 第 2 步：解析成 numpy 数组字典
    print("Creating pickle file ...")
    with open(save_file, "wb") as f:       # 第 3 步：wb = 二进制写，创建 .pkl
        pickle.dump(dataset, f, -1)        # dump = 存档；-1 = 最高压缩协议，序列化协议版本，可省略不写
    print("Done!")


def _change_one_hot_label(X):
    """把标签数组 [5,0,4,...] 转成 one-hot 矩阵
    例：标签 5 → [0,0,0,0,0,1,0,0,0,0]"""
    T = np.zeros((X.size, 10))             # 全零矩阵：N 行 × 10 列（0~9 共 10 类）
    for idx, row in enumerate(T):          # 逐行处理，idx = 样本序号
        row[X[idx]] = 1                    # 在该样本自己的标签位置上放 1
    return T


def load_mnist(normalize=True, flatten=True, one_hot_label=False):
    """读入MNIST数据集

    Parameters
    ----------
    normalize : 将图像的值从0~255 normalize 到 0~1
    flatten : 是否将图像展开为一维数组
    one_hot_label : one_hot为 True 时，标签以 one-hot 数组返回

    Returns
    -------
    (训练图像, 训练标签), (测试图像, 测试标签)
    """
    if not save_file.exists():             # 缓存不存在（首次运行）
        init_mnist()                       #   → 下载 + 解析 + 生成 pickle

    with open(save_file, "rb") as f:       # rb = 二进制读缓存文件
        dataset = pickle.load(f)           # load = 读档，还原出 4 个 numpy 数组

    if normalize:                          # 需要归一化时
        for key in ("train_img", "test_img"):
            # 像素从 0~255 整数 → 0.0~1.0 浮点数（神经网络输入习惯）
            dataset[key] = dataset[key].astype(np.float32) / 255.0

    if one_hot_label:                      # 需要标签转 one-hot 时
        dataset["train_label"] = _change_one_hot_label(dataset["train_label"])
        dataset["test_label"] = _change_one_hot_label(dataset["test_label"])

    if not flatten:                        # 不展平 = 输出成 CNN 用的 4 维格式
        for key in ("train_img", "test_img"):
            # (N, 784) → (N, 1, 28, 28)：-1 自动算样本数，1=灰度通道数】
            # 之前转成了(N, 784)，现在要还原成(N, 1, 28, 28)
            # 卷积层规定输入必须是这个 4 维格式，因为它要回答三个问题才能干活：有几张图（N）、每张图几层网格（通道数）、网格多大（高×宽）。
            # (N, 784) 只是“784 个数排一排”，卷积层从里面看不出网格结构，没法滑窗。
            dataset[key] = dataset[key].reshape(-1, 1, 28, 28)

    # 按书里的约定返回：((训练图, 训练标签), (测试图, 测试标签))
    return (dataset["train_img"], dataset["train_label"]), (
        dataset["test_img"],
        dataset["test_label"],
    )


# 直接运行本文件时（python mnist.py）执行完整初始化，方便单独下载数据
if __name__ == "__main__":
    init_mnist()
