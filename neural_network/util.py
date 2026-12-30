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


def im2col(input_data, filter_h, filter_w, stride=1, pad=0):
    """im2col: 把 4 维输入图像展开成 2 维矩阵, 让卷积退化成一次矩阵乘法
    做法是"按滤波器窗口取块": 滤波器每挪到一个位置, 就把该位置覆盖的
    (C, filter_h, filter_w) 小块拉直成一行; 滑完全部位置,
    每张图得到 out_h*out_w 行——卷积的所有窗口数据集中到一张 2 维表里
    之后 Conv 层只需 W(输出通道数, C*filter_h*filter_w) 一次矩阵乘法即可,
    代价是内存复制放大, 换来计算速度的大幅提升

    Parameters
    ----------
    input_data : 由(数据量N, 通道C, 高H, 长W)的4维数组构成的输入数据
    filter_h : 滤波器的高
    filter_w : 滤波器的长
    stride : 步幅(滤波器每次滑动几个像素)
    pad : 填充(输入四周补几圈0, 控制输出尺寸)

    Returns
    -------
    col : 2维数组, 形状 (N*out_h*out_w, C*filter_h*filter_w)
        每行 = 一个滤波器窗口位置上拉直的全部输入数据
    """
    N, C, H, W = input_data.shape  # 拆出: 样本数/通道数/高/宽
    out_h = (H + 2*pad - filter_h)//stride + 1  # 输出高: 卷积的标准尺寸公式(整除向下取)
    out_w = (W + 2*pad - filter_w)//stride + 1  # 输出宽: 同上

    img = np.pad(input_data, [(0,0), (0,0), (pad, pad), (pad, pad)], 'constant')  # 四周补0: N和C维不补((0,0)), 只有H/W维各补pad圈
    col = np.zeros((N, C, filter_h, filter_w, out_h, out_w))  # 结果容器: (C,FH,FW)的小块 × (out_h,out_w)个窗口位置

    for y in range(filter_h):        # 双层循环"切块": 只循环 FH*FW 次(不是窗口位置数), 靠切片一次搬一大块
        y_max = y + stride*out_h     # y 方向切片终点: 窗口内相对偏移 y 对应原图最后一段的终点
        for x in range(filter_w):
            x_max = x + stride*out_w
            # 核心一行: 对所有 out_h*out_w 个窗口位置, 同时取出窗口内偏移(y,x)处的像素;
            # col 的前4维 (N,C,FH,FW) = "窗口内第(通道,相对y,相对x)个元素",
            # 后2维 (out_h,out_w) = "这是第几个窗口位置"
            col[:, :, y, x, :, :] = img[:, :, y:y_max:stride, x:x_max:stride]

    # 重排+拉直成 2 维:
    # transpose(0,4,5,1,2,3): (N,C,FH,FW,OH,OW) -> (N,OH,OW,C,FH,FW), 把"窗口位置"提到前面
    # reshape(N*out_h*out_w, -1): 每 (C,FH,FW) 拉直成一行 -> 每行一个窗口的全部输入
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N*out_h*out_w, -1)
    return col


def col2im(col, input_shape, filter_h, filter_w, stride=1, pad=0):
    """col2im: im2col 的逆操作, 把 2 维矩阵还原回 4 维图像
    用途: 卷积层的反向传播——dW 用矩阵乘法就能算, 而 dL/dx 需要
    把矩阵形式的 dcol "摊回"原图, 交给下一层继续反传

    与 im2col 的关键区别: 用 += 累加而不是 = 覆盖。
    步幅 < 滤波器尺寸时窗口互相重叠, 同一原图像素被多个窗口共享,
    反向传播遵循"多路传播的梯度要相加", 覆盖会丢梯度

    Parameters
    ----------
    col : 2维数组, 形状同 im2col 输出 (N*out_h*out_w, C*filter_h*filter_w)
        (实际传入的通常是梯度 dcol, 不是数据)
    input_shape : 输入数据的形状（例：(10, 1, 28, 28)）
    filter_h : 滤波器的高
    filter_w : 滤波器的长
    stride : 步幅
    pad : 填充

    Returns
    -------
    img : 4维数组, 形状同输入 (N, C, H, W)
        每个元素 = 共享该像素的所有窗口位置传来的梯度之和(即 dL/dx)
    """
    N, C, H, W = input_shape  # 原始输入形状
    out_h = (H + 2*pad - filter_h)//stride + 1  # 输出高: 与 im2col 同一公式
    out_w = (W + 2*pad - filter_w)//stride + 1  # 输出宽
    # 先还原 6 维, 与 im2col 的 transpose+reshape 严格互逆:
    # (N*OH*OW, C*FH*FW) -> reshape (N,OH,OW,C,FH,FW) -> transpose -> (N,C,FH,FW,OH,OW)
    col = col.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(0, 3, 4, 5, 1, 2)

    # 画布比 padding 后的图再宽出 stride-1: 防止 y:y_max:stride 切片在
    # 步幅>1 时越界访问(最后一个窗口的终点会超出原 padding 边界), 多余部分最后裁掉
    img = np.zeros((N, C, H + 2*pad + stride - 1, W + 2*pad + stride - 1))
    for y in range(filter_h):        # 与 im2col 相同的"切块"循环, 但方向相反: 分发/累加而非收集
        y_max = y + stride*out_h
        for x in range(filter_w):
            x_max = x + stride*out_w
            # 把窗口内偏移(y,x)处的梯度, 加回到所有 out_h*out_w 个对应的原图位置;
            # += 是灵魂: 重叠窗口的梯度逐份累加(多路传播梯度相加), 写成 = 会互相覆盖丢梯度
            img[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]

    # 裁掉 pad 圈(当初补的0上的梯度没有意义)和因 stride 多出来的边角, 还原成输入形状
    return img[:, :, pad:H + pad, pad:W + pad]