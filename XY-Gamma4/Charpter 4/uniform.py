import numpy as np
import matplotlib.pyplot as plt

# 模型参数，J = 1
Gamma = 0.6
gamma = 0.6
alpha = -0.5

a = np.sqrt(Gamma**2 * (1.0 + alpha)**2 + gamma**2)
D = gamma**2 + 4.0 * alpha * Gamma**2
s = np.sqrt(-D)
h_c = np.sqrt(1.0 - D)
h_max = 1.5

# 三段网格，显式包含 h = 1 和 h = h_c
h = np.concatenate([
    np.linspace(0.0, 1.0, 400, endpoint=False),
    np.linspace(1.0, h_c, 400, endpoint=False),
    np.linspace(h_c, h_max, 400),
])

# 第一式 f_Q^1
f_q1 = np.full_like(h, 2.0 * a / (1.0 + a))

above_one = h > 1.0
h_above_one = h[above_one]
x = np.sqrt(h_above_one**2 + a**2 - 1.0)
f_q1[above_one] = 2.0 * a**2 / (x * (x + h_above_one))

# 第二式 f_Q^2 = f_Q^1 - correction
# h >= h_c 时修正项为零，h = h_c 取连续极限。
correction = np.zeros_like(h)
prefactor = 4.0 * a**2 / (np.pi * (a**2 - 1.0))

low = h <= 1.0
correction[low] = prefactor * (
    np.arctan(s) - np.arctan(s / a) / a
)

gapless_high = (h > 1.0) & (h < h_c)
h_gapless = h[gapless_high]
x_gapless = np.sqrt(a**2 + h_gapless**2 - 1.0)
y_gapless = np.sqrt(np.maximum(1.0 - D - h_gapless**2, 0.0))

correction[gapless_high] = prefactor * (
    np.arctan(y_gapless / h_gapless)
    - (h_gapless / x_gapless) * np.arctan(y_gapless / x_gapless)
)

f_q2 = f_q1 - correction

# 并排画两幅图，使用相同的横纵坐标尺度
fig, axes = plt.subplots(
    1, 2, figsize=(10, 4), sharex=True, sharey=True,
    constrained_layout=True,
)

axes[0].plot(h, f_q1, color="tab:blue", linewidth=2)
axes[0].set_title(r"$f_Q^1(h)$")

axes[1].plot(h, f_q2, color="tab:orange", linewidth=2)
axes[1].set_title(r"$f_Q^2(h)$")

for ax in axes:
    ax.axvline(1.0, color="0.45", linestyle="--", label=r"$h=1$")
    ax.axvline(h_c, color="0.45", linestyle=":", label=r"$h=h_c$")
    ax.set_xlim(0.0, h_max)
    ax.set_xlabel(r"$h$")
    ax.grid(alpha=0.2)

axes[0].set_ylabel(r"$f_Q$")
axes[1].legend(frameon=False)

plt.show()