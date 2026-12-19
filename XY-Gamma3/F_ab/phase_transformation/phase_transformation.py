"""每个 alpha 一张图，左右对比 q = 0 和 q = π 的 F_zz(h)，标出临界场 h_c。"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator


ALPHAS = (0.5, -0.5)


def ground_state_modes(J, gamma, Gamma, alpha, h, N):
    """比较奇、偶宇称扇区的基态能量，返回基态的动量与准粒子占据数。"""
    indices = np.arange(N)
    k_even = 2 * np.pi * (indices - (N - 1) / 2) / N
    k_odd = 2 * np.pi * (indices - (N - 2) / 2) / N
    pairing_strength = J**2 * gamma**2 + Gamma**2 * (alpha + 1)**2

    sectors = []
    for parity, k in enumerate((k_even, k_odd)):
        sin_k = np.sin(k)
        epsilon = 2 * Gamma * (1 - alpha) * sin_k + 2 * np.sqrt(
            (J * np.cos(k) - h)**2 + pairing_strength * sin_k**2
        )
        if parity == 1:
            epsilon[N // 2 - 1] = 2 * (J - h)
            epsilon[-1] = -2 * (J + h)

        occupations = (epsilon < 0).astype(int)
        if occupations.sum() % 2 != parity:
            index = np.argmin(np.abs(epsilon))
            occupations[index] = 1 - occupations[index]

        energy = np.dot(epsilon, occupations - 0.5)
        sectors.append((energy, parity, k, occupations))

    _, parity, k, occupations = min(sectors, key=lambda state: state[0])
    return parity, k, occupations


def fermion_correlations(J, gamma, Gamma, alpha, h, N):
    parity, k, occupations = ground_state_modes(J, gamma, Gamma, alpha, h, N)
    a_k = J * np.cos(k) - h
    b_k = (-Gamma * (alpha + 1) + 1j * J * gamma) * np.sin(k)
    pairing = np.abs(b_k)
    R_k = np.hypot(a_k, pairing)

    # 奇宇称扇区的 k=0、π 单模沿用 u_k=1、v_k=0。
    paired = R_k > 0
    if parity == 1:
        paired[[N // 2 - 1, -1]] = False

    ratio = a_k[paired] / R_k[paired]
    phase = np.ones_like(b_k)
    np.divide(b_k, pairing, out=phase, where=pairing > 0)
    u_k = np.ones_like(a_k)
    v_k = np.zeros_like(b_k)
    u_k[paired] = np.sqrt((1 + ratio) / 2)
    v_k[paired] = phase[paired] * np.sqrt((1 - ratio) / 2)

    occupations_minus = occupations[::-1]
    if parity == 1:
        occupations_minus = np.roll(occupations_minus, -1)

    n_k = u_k**2 * occupations + np.abs(v_k)**2 * (1 - occupations_minus)
    p_k = u_k * v_k * (1 - occupations - occupations_minus)
    return n_k, p_k


def longitudinal_form_factors(J, gamma, Gamma, alpha, h, N):
    """用同一组 C_zz(r) 计算 F_zz(0) 和 F_zz(π)，保留有限链求和权重。"""
    n_k, p_k = fermion_correlations(J, gamma, Gamma, alpha, h, N)

    # 动量网格起点只引入整体相位，C_zz(r) 所需的模平方保持一致。
    G_r = np.fft.ifft(n_k)
    P_r = np.fft.fft(p_k) / N
    Czz = 4 * (np.abs(P_r)**2 - np.abs(G_r)**2)
    mz = 1 - 2 * n_k.mean()
    Czz[0] = 1 - mz**2

    distances = np.arange(1, N)
    weights = N - distances
    # q=π 时 cos(πj)cos(π(j+r))=(-1)^r，奇数距离的贡献反号。
    alternating = 1 - 2 * (distances % 2)
    onsite = N * Czz[0]
    f_zero = onsite + 2 * np.dot(weights, Czz[1:])
    f_pi = onsite + 2 * np.dot(weights * alternating, Czz[1:])
    return f_zero, f_pi


def longitudinal_form_factor(J, gamma, Gamma, alpha, h, N):
    """保留原来只返回 F_zz(0) 的调用方式。"""
    return longitudinal_form_factors(J, gamma, Gamma, alpha, h, N)[0]


def critical_field(J, gamma, Gamma, alpha):
    """由能谱得到正场相边界，同一 alpha 的两个 q 共用该位置。"""
    excess = -4 * alpha * Gamma**2 - (J * gamma)**2
    return np.sqrt(J**2 + max(0.0, excess))


def plot_pair(h_values, values_zero, values_pi, alpha, h_c):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True, layout="constrained")
    fig.canvas.manager.set_window_title(f"F_zz  alpha={alpha:g}")
    color = "#00647D" if alpha > 0 else "#A34830"
    in_range = h_values[0] <= h_c <= h_values[-1]
    for ax, values, label in zip(
        axes, (values_zero, values_pi), ("a", "b")
    ):
        ax.annotate(
            label, xy=(0, 0), xycoords="axes fraction",
            xytext=(-25, -24), textcoords="offset points",
            ha="center", va="center", fontsize=15, fontweight="bold",
            annotation_clip=False, clip_on=False,
        )
        ax.plot(h_values, values, color=color, linewidth=1.8)
        ax.set(xlabel=r"$h$", ylabel=r"$F_{zz}$", xlim=(h_values[0], h_values[-1]))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        if in_range:
            ax.axvline(h_c, color="0.35", linestyle="--", linewidth=1, zorder=1.5)

    # 两个子图共用横轴，只需设置一次，避免 h_c 与邻近刻度重叠。
    if in_range:
        ticks = axes[0].get_xticks()
        gap = (ticks[1] - ticks[0]) / 2
        axes[0].xaxis.set_major_locator(FixedLocator(ticks[np.abs(ticks - h_c) > gap]))
        axes[0].set_xticks([h_c], [r"$h_c$"], minor=True)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--N", type=int, default=1000)
    parser.add_argument("--h-min", type=float, default=0.0)
    parser.add_argument("--h-max", type=float, default=2.0)
    parser.add_argument("--h-points", type=int, default=801)
    parser.add_argument("--no-show", action="store_true", help="只保存合图，不弹出图窗")
    args = parser.parse_args()

    if args.N < 2 or args.N % 2:
        parser.error("N 必须是正偶数。")
    if not np.isfinite([args.h_min, args.h_max]).all() or args.h_min >= args.h_max:
        parser.error("h 的上下限必须有限，且 --h-min 必须小于 --h-max。")
    if args.h_points < 2:
        parser.error("--h-points 必须至少为 2。")

    output_dir = Path(__file__).resolve().parent
    h_values = np.linspace(args.h_min, args.h_max, args.h_points)
    for alpha in ALPHAS:
        values_zero, values_pi = np.asarray([
            longitudinal_form_factors(args.J, args.gamma, args.Gamma, alpha, h, args.N)
            for h in h_values
        ]).T
        h_c = critical_field(args.J, args.gamma, args.Gamma, alpha)
        fig = plot_pair(h_values, values_zero, values_pi, alpha, h_c)
        path = output_dir / f"Fzz_alpha_{alpha:g}_q_0_pi.png"
        fig.savefig(path, dpi=300)
        print(path)
        if args.no_show:
            plt.close(fig)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
