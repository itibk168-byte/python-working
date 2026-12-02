#  方法一：撒豆游戏
# import random as rnd
#
# total = 1000000
# in_count = 0
#
# for i in range(total):
#     x = rnd.random()
#     y = rnd.random()
#
#     r = (x ** 2 + y ** 2) ** 0.5
#     if r <= 1:
#         in_count += 1
#
# pi = 4 * in_count / total
# print(f"π是{pi}")

# 方法二：蒙特卡洛直升机场
import numpy as np
import random as rnd
import matplotlib.pyplot as plt

step = 1000000
step_size = 0.02
x,y = 0.0,0.0
xs,ys = [x],[y]
in_count = 0
total = 0

for i in range(step):
    theta = rnd.uniform(-np.pi, np.pi)
    next_x = x + step_size * np.cos(theta)
    next_y = y + step_size * np.sin(theta)
    if -1.0 < next_x < 1.0 and -1.0 < next_y < 1.0:
        x,y = next_x,next_y
        total += 1
    if x ** 2 + y ** 2 < 1.0:
        in_count += 1
    xs.append(x)
    ys.append(y)

pi = 4 * in_count / total
print(f"π是{pi}")

plt.plot(xs,ys, linewidth=0.5, alpha=0.6)
plt.gca().add_patch(plt.Circle((0, 0), 1, color='r', fill=False))
plt.gca().add_patch(plt.Rectangle((-1, -1), 2, 2, color='k', fill=False))
plt.axis('equal')
plt.show()
