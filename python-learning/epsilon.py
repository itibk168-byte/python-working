import numpy as np
import matplotlib.pyplot as plt


def epsilon(k, gamma, Gamma, alpha, h, J=1, parity=None):
    """计算有符号色散。奇宇称扇区单独处理 k=0 和 k=±π。"""
    k = np.asarray(k, dtype=float)
    a2 = (J * gamma)**2 + Gamma**2 * (1 + alpha)**2
    symmetric_term = 2 * np.sqrt(
        a2 * np.sin(k)**2 + (J * np.cos(k) - h)**2
    )
    asymmetric_term = 2 * Gamma * (1 - alpha) * np.sin(k)
    energy = symmetric_term + asymmetric_term

    if parity == -1:
        energy = np.where(
            np.isclose(k, 0, rtol=0, atol=1e-12), 2 * (J - h), energy
        )
        energy = np.where(
            np.isclose(np.abs(k), np.pi, rtol=0, atol=1e-12),
            -2 * (J + h),
            energy,
        )
    return energy


def N_(k, gamma, Gamma, alpha, h, J=1, parity=None):
    """返回同一宇称扇区中负能模式的数目。"""
    energy = epsilon(k, gamma, Gamma, alpha, h, J=J, parity=parity)
    return int(np.count_nonzero(energy < 0))


def epsilon_min(k, gamma, Gamma, alpha, h, J=1, parity=None):
    """返回 min|epsilon|，结果非负。"""
    energy = epsilon(k, gamma, Gamma, alpha, h, J=J, parity=parity)
    return float(np.min(np.abs(energy)))


def zero_points(gamma, Gamma, alpha, h, J=1):
    """解析求连续色散的两个零点，按 K_L < K_R 返回。"""
    a2 = (J * gamma)**2 + Gamma**2 * (1 + alpha)**2
    tilt = Gamma * (1 - alpha)
    D = a2 - tilt**2
    discriminant = D * (h**2 - J**2 + D)

    if D >= 0 or discriminant <= 0:
        raise ValueError("当前参数下没有由两个不同零点限定的负能区间。")

    # epsilon(k)=0 平方后，对 cos(k) 解二次方程。
    delta = np.sqrt(discriminant)
    cos_k = np.array([J * h - delta, J * h + delta]) / (J**2 - D)

    # 允许端点 k=0、±π 处的浮点舍入误差。
    if np.any(np.abs(cos_k) > 1 + 1e-12):
        raise ValueError("当前参数下未找到两个位于布里渊区内的零点。")

    # 原方程要求 tilt * sin(k) <= 0，据此选取 k 的符号。
    roots = -np.sign(tilt) * np.arccos(np.clip(cos_k, -1, 1))
    K_L, K_R = np.sort(roots)
    return K_L, K_R


def plot():
    J = 1
    gamma, Gamma, alpha, h = 0.6, 0.6, -0.5, 0.4
    k = np.linspace(-np.pi, np.pi, 1001)
    energy = epsilon(k, gamma, Gamma, alpha, h, J=J)
    K_L, K_R = zero_points(gamma, Gamma, alpha, h, J=J)

    fig, ax = plt.subplots()
    shade_color = "#D67B53"

    # 两段背景阴影。镜像区间的左端点是 -K_R。
    for left, right in [(K_L, K_R), (-K_R, -K_L)]:
        ax.axvspan(left, right, color=shade_color, alpha=0.18, lw=0)
        for x in (left, right):
            ax.axvline(x, color=shade_color, linestyle="--", linewidth=1)

    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.plot(k, energy, color="C0", zorder=3)
    ax.scatter([K_L, K_R], [0, 0], color="C0", s=24, zorder=4)

    ax.annotate(
        r"$K_L$", (K_L, 0), xytext=(-7, 8),
        textcoords="offset points", ha="right", va="bottom",
    )
    ax.annotate(
        r"$K_R$", (K_R, 0), xytext=(7, 8),
        textcoords="offset points", ha="left", va="bottom",
    )

    ax.set_xlabel("k")
    ax.set_ylabel(r"$\epsilon(k)$")
    ax.set_title(fr"$J={J},\Gamma={Gamma},\alpha={alpha}$")

    fig.savefig(
        r"D:\python-code\python-working\XY-Gamma\picture\energy_spectrum.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()


if __name__ == "__main__":
    plot()