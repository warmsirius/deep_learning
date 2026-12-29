import numpy as np

def shuffle_dataset(x, t):
    """打乱数据集: 把输入 x 和标签 t 用同一套随机顺序重排
    用途: 训练前必须打乱数据——原始 MNIST 等数据常按类别排好序,
    不打乱的话每个 mini-batch 里全是同类样本, SGD 会学歪
    关键点: x 和 t 必须用同一个 permutation 重排, 否则样本和标签对不上号

    Parameters
    ----------
    x : 输入数据, 2 维 (样本数, 特征数) 或 4 维 (样本数, 通道, 高, 宽)
    t : 标签数据, 形状第一维与 x 一致(一一对应)

    Returns
    -------
    (x, t) : 打乱后的新数组(原数组不变)
    """
    # 生成 0 ~ 样本数-1 的随机排列, 如 [3, 0, 2, 1];
    # 这是唯一的"随机源", x 和 t 都用它, 保证配对关系不变
    permutation = np.random.permutation(x.shape[0])
    if x.ndim != 2:
        # 4 维图像数据: 按第 0 维(样本维)重排, 后三维原样保留
        x = x[permutation,:,:,:]
    else:
        # 2 维扁平数据: 同样只重排样本维
        x = x[permutation,:]
    t = t[permutation]  # 标签跟着同一个顺序走, 样本和标签仍然一一对应
    return x, t
