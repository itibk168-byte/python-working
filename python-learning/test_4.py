import numpy as np
from scipy.integrate import quad


x_l = 0
x_r = 10
nu = 5
sigma = 1

x = np.linspace(x_l, x_r, 100)
y = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp((-(x-nu) ** 2) / (2 * sigma ** 2))


def f(t):
    return np.exp(-0.5 * ((t - nu) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))

y1 = np.array([quad(f, x_l, upper)[0] for upper in x])

import  matplotlib.pyplot as plt

fig,axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")

# 第一张图
ax = axes[0]
ax.plot(x, y, color="#00647D", linewidth=2)

ax.set(
    xlabel=r"x",
    ylabel=r"",
    title=(r""),
    xlim=(x_l, x_r),                            # x轴范围
    xticks=np.linspace(x_l, x_r, 10),        # x轴刻度线
)

ax.margins(y=0.18)           # 在 Y 轴数据范围的顶部和底部各增加 18% 的空白。
ax.spines[["top", "right"]].set_visible(False)  # 隐藏顶部和右侧边框
ax.grid(axis="y", alpha=0.2) # 添加极淡的横向网格线,透明度设为 0.2（1.0 是完全不透明）

# 第二张图
ax = axes[1]
ax.plot(x, y1, color="#00647D", linewidth=2)

ax.set(
    xlabel=r"x",
    ylabel=r"",
    title=(r""),
    xlim=(x_l, x_r),                            # x轴范围
    xticks=np.linspace(x_l, x_r, 10),        # x轴刻度线
)

ax.margins(y=0.18)           # 在 Y 轴数据范围的顶部和底部各增加 18% 的空白。
ax.spines[["top", "right"]].set_visible(False)  # 隐藏顶部和右侧边框
ax.grid(axis="y", alpha=0.2) # 添加极淡的横向网格线,透明度设为 0.2（1.0 是完全不透明）

plt.show()