from pathlib import Path

#############################################
# 1.plot.plot() + np.ndarray 绘制折线图    ###
############################################
import matplotlib.pyplot as plt
import numpy as np

x1 = np.array([0, 0.5, 1, 1.5, 2])
y1 = np.sin(x1)

x2 = np.array([0, 0.5, 1, 1.5, 2])
y2 = np.cos(x2)

plt.plot(x1, y1, label='sin(x)')
plt.plot(x2, y2, label='cos(x)')
plt.legend(loc="upper right", ncol=2, fontsize=10)

#######################################################
# 2.plot.imshow() 结合 image.imread() 读取图片并显示  ####
#######################################################
import matplotlib.image as mpimg

img = mpimg.imread(Path(__file__).parent / "dataset/star.jpeg")
print(img.shape) #(800, 1422, 3) RGB图

plt.figure() # 新建figure，避免画到上面的坐标轴上
plt.imshow(img) # 绘制图
plt.show() # 一次性显示所有figure