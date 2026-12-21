"""计算 XY–Γ 链的最优 QFI，并画出沿 h 和 alpha 的参数截线。"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


FIXED_ALPHAS = (-0.5, 0.5)
FIXED_FIELDS = (0.5, 1.25)
COLORS = ("#0072B2", "#D55E00")
LINE_STYLES = ("-", "--")


def ground_state_sector(J, gamma, Gamma, alpha, h, N):
    """Return the ground-state occupation in the lowest-energy parity sector."""
    if N < 2 or N % 2:
        raise ValueError("N 必须是正偶数")

    momenta = np.arange(N)
    grids = (
        2 * np.pi * (momenta - (N - 1) / 2) / N,
        2 * np.pi * (momenta - (N - 2) / 2) / N,
    )
    single = [N // 2 - 1, N - 1]  # 奇宇称扇区的 k=0, pi
    candidates = []

    for parity, k in enumerate(grids):
        xi = J * np.cos(k) - h
        delta = (-Gamma * (1 + alpha) + 1j * J * gamma) * np.sin(k)
        E = np.hypot(xi, np.abs(delta))
        epsilon = 2 * (Gamma * (1 - alpha) * np.sin(k) + E)

        if parity == 1:
            epsilon[single] = 2 * xi[single]

        occupied = (epsilon < 0).astype(int)
        if occupied.sum() % 2 != parity:
            idx = np.argmin(np.abs(epsilon))
            occupied[idx] = 1 - occupied[idx]

        energy = np.dot(epsilon, occupied - 0.5)
        candidates.append((energy, parity, k, xi, delta, E, occupied))

    return min(candidates, key=lambda item: item[0])


def momentum_state(J, gamma, Gamma, alpha, h, N):
    _, parity, k, xi, delta, E, occupied = ground_state_sector(J, gamma, Gamma, alpha, h, N)
    occupied_minus = np.roll(occupied[::-1], -1) if parity else occupied[::-1]
    R = 1 - occupied - occupied_minus
    D = occupied - occupied_minus

    xi_E = np.divide(xi, E, out=np.ones_like(E), where=E > 0)
    delta_E = np.divide(delta, E, out=np.zeros_like(delta), where=E > 0)
    n_k = 0.5 * (1 + D - R * xi_E)
    p_k = 0.5 * R * delta_E

    if parity == 1:
        single = [N // 2 - 1, N - 1]
        n_k[single] = occupied[single]
        p_k[single] = 0

    return n_k, p_k, k


def pfaffian(matrix):
    """用带选主元的消元计算偶阶反对称矩阵的 Pfaffian。"""
    work = matrix.copy()
    result = 1.0 + 0.0j

    for i in range(0, len(work), 2):
        j = i + 1 + np.argmax(np.abs(work[i, i + 1:]))
        if work[i, j] == 0:
            return 0.0j

        if j != i + 1:
            work[[i + 1, j], :] = work[[j, i + 1], :]
            work[:, [i + 1, j]] = work[:, [j, i + 1]]
            result = -result

        pivot = work[i, i + 1]
        result *= pivot
        u = work[i, i + 2:]
        v = work[i + 1, i + 2:]
        work[i + 2:, i + 2:] += (np.outer(v, u) - np.outer(u, v)) / pivot

    return result


def spin_correlations(n_k, p_k, k):
    """返回 Cab，行顺序为 xx, xy, xz, yx, yy, yz, zx, zy, zz。"""
    N = len(k)
    r = np.arange(N // 2 + 1)
    phase = np.exp(1j * r[:, None] * k)
    G = np.sum(phase * n_k, axis=1) / N
    P = np.sum(phase.conj() * p_k, axis=1) / N

    aa = G - G.conj() + P - P.conj()
    ab = -G - G.conj() - P - P.conj()
    ba = G + G.conj() - P - P.conj()
    bb = -G + G.conj() + P - P.conj()
    contractions = np.stack((aa, ab, ba, bb), axis=1).reshape(r.size, 2, 2)

    mz = 1 - 2 * np.mean(n_k)
    contractions[0] = [[1, mz], [-mz, -1]]

    # 算符顺序为 A_0, B_0, A_1, B_1, ...
    size = 2 * r.size
    rows, cols = np.triu_indices(size, k=1)
    values = contractions[cols // 2 - rows // 2, rows % 2, cols % 2]
    matrix = np.zeros((size, size), dtype=complex)
    matrix[rows, cols] = values
    matrix[cols, rows] = -values

    # 固定宇称下，xz、yz、zx、zy 四个分量为零。
    Cab = np.zeros((9, r.size), dtype=complex)
    Cab[:, 0] = [1, 0, 0, 0, 1, 0, 0, 0, 1 - mz**2]
    Cab[8, 1:] = 4 * (np.abs(P[1:])**2 - np.abs(G[1:])**2)

    # 将 A_0、B_0 放到最后，复用中间格点的成对消元。
    order = np.r_[np.arange(2, size), 0, 1]
    work = matrix[np.ix_(order, order)]
    prefactor = 1.0 + 0.0j

    for distance in range(1, r.size):
        left = 2 * (distance - 1)
        Cab[0, distance] = prefactor * work[-1, left]
        Cab[4, distance] = -prefactor * work[-2, left + 1]
        Cab[1, distance] = Cab[3, distance] = 0.5j * prefactor * (
            work[-1, left + 1] + work[-2, left]
        )

        if distance == r.size - 1:
            break

        pivot = work[left, left + 1]
        tail = left + 2
        u, v = work[left, tail:], work[left + 1, tail:]
        scale = max(1.0, np.max(np.abs(u)), np.max(np.abs(v)))
        if abs(pivot) < 0.01 * scale:
            break

        prefactor *= pivot
        work[tail:, tail:] += (np.outer(v, u) - np.outer(u, v)) / pivot

    # 主元偏小时，对剩余距离分别计算带选主元的 Pfaffian。
    def wick(left, middle, right):
        indices = np.r_[left, middle, right]
        return pfaffian(matrix[np.ix_(indices, indices)])

    for r_i in range(distance + 1, r.size):
        a_r = 2 * r_i
        middle = np.arange(2, a_r)
        Cab[0, r_i] = wick(1, middle, a_r)
        Cab[4, r_i] = -wick(0, middle, a_r + 1)
        Cab[1, r_i] = Cab[3, r_i] = 0.5j * (
            wick(1, middle, a_r + 1) + wick(0, middle, a_r)
        )

    # 对称关联在周期链上满足 Cab(N-r) = Cab(r)。
    return np.real_if_close(np.concatenate((Cab, Cab[:, -2:0:-1]), axis=1))


def form_factor_weights(N):
    """构造周期链离散波矢 q=2πm/N（0≤m≤N/2）的余弦权重。"""
    m = np.arange(N // 2 + 1)
    q = np.pi * (2 * m / N)
    r = np.arange(N)
    length = N - r
    weights = np.empty((q.size, N))

    k = q[1:-1, None]
    weights[1:-1] = 0.5 * (
        length * np.cos(k * r) - np.sin(k * r) / np.tan(k)
    )
    weights[0] = length
    weights[-1] = length * (-1)**r
    weights[:, 1:] *= 2
    return weights.T


def optimal_qfi(J, gamma, Gamma, alpha, h, N, weights):
    """对每个 q 求 QFI 矩阵的最大本征值，再在离散波矢上取最大值。"""
    Cab = spin_correlations(*momentum_state(J, gamma, Gamma, alpha, h, N))
    matrices = (Cab @ weights).T.reshape(-1, 3, 3)
    matrices = 0.5 * (matrices + matrices.swapaxes(1, 2).conj())
    return float(np.linalg.eigvalsh(matrices)[:, -1].max())


def plot_qfi_slices(J, gamma, Gamma, N, points):
    weights = form_factor_weights(N)
    fields = np.linspace(0.0, 2.0, points)
    alphas = np.linspace(-1.0, 1.0, points)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True,
                             layout="constrained")
    for alpha, color, style in zip(FIXED_ALPHAS, COLORS, LINE_STYLES):
        qfi = [optimal_qfi(J, gamma, Gamma, alpha, h, N, weights) for h in fields]
        axes[0].plot(fields, qfi, color=color, linestyle=style, linewidth=1.6,
                     label=rf"$\alpha={alpha:g}$")

    for h, color, style in zip(FIXED_FIELDS, COLORS, LINE_STYLES):
        qfi = [optimal_qfi(J, gamma, Gamma, alpha, h, N, weights) for alpha in alphas]
        axes[1].plot(alphas, qfi, color=color, linestyle=style, linewidth=1.6,
                     label=rf"$h={h:g}$")

    axes[0].set(xlabel=r"$h$", xlim=(fields[0], fields[-1]))
    axes[1].set(xlabel=r"$\alpha$", xlim=(alphas[0], alphas[-1]))
    axes[0].set_xticks(np.linspace(fields[0], fields[-1], 5))
    axes[1].set_xticks(np.linspace(alphas[0], alphas[-1], 5))
    fig.supylabel(r"$F_Q^{\mathrm{opt}}$", fontsize=13)
    axes[0].set_ylim(bottom=0)
    axes[0].yaxis.set_major_locator(MaxNLocator(5))
    for ax, label in zip(axes, ("(a)", "(b)")):
        ax.tick_params(axis="both", direction="in", labelsize=10)
        ax.xaxis.label.set_fontsize(12)
        ax.text(0, 1.025, label, transform=ax.transAxes, va="bottom",
                fontsize=11, fontweight="semibold")
        ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.83),
                  frameon=False, fontsize=10)

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--N", type=int, default=100)
    parser.add_argument("--points", type=int, default=401, help="每条曲线的采样点数")
    args = parser.parse_args()

    if args.N < 2 or args.N % 2:
        parser.error("--N 必须是大于或等于 2 的偶数")
    if args.points < 2:
        parser.error("--points 必须至少为 2")
    if not np.isfinite([args.J, args.gamma, args.Gamma]).all():
        parser.error("--J、--gamma 和 --Gamma 必须为有限数值")

    fig = plot_qfi_slices(args.J, args.gamma, args.Gamma, args.N, args.points)
    output_path = Path(__file__).resolve().with_name("F_opt.png")
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure: {output_path}")


if __name__ == "__main__":
    main()
