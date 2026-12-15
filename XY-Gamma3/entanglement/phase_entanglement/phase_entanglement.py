"""绘制 XY–Gamma 链的可认证纠缠深度相图。

使用余弦加权 QFI 见证。对每个参数点和每个 q，将最大 QFI 与
k-可产生态上界 B_k(q) 比较，取所有 q 中能认证的最大纠缠深度下界。
深度下界为 1 表示该见证没有认证出多体纠缠。
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import BoundaryNorm


DEFAULT_OUTPUT = (
    Path(r"D:\python-code\python-working\XY-Gamma3\entanglement\phase_entanglement")
    / "entanglement_depth_phase.png"
)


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
    return np.concatenate((Cab, Cab[:, -2:0:-1]), axis=1).real


def weighted_bounds(N):
    """计算各个动量处的 k-可产生态上界，k=1,…,N−1。"""
    q = 2 * np.pi * np.arange(N // 2 + 1) / N
    sites = np.arange(1, N + 1)
    widths = np.sort(np.abs(np.cos(q[:, None] * sites)), axis=1)[:, ::-1]
    bounds = np.empty((N - 1, q.size))

    for k in range(1, N):
        block_widths = np.add.reduceat(widths, np.arange(0, N, k), axis=1)
        bounds[k - 1] = np.sum(block_widths**2, axis=1)

    return bounds


def certified_depth(Cab, bounds):
    """比较相同动量的见证值和上界，得到可认证纠缠深度下界。"""
    N = Cab.shape[1]

    # 对 q=2πm/N，余弦加权和可用 FFT 计算。q=0、π 的权重是其余动量的两倍。
    matrices = np.fft.rfft(Cab, axis=1).real.T.reshape(N // 2 + 1, 3, 3)
    matrices *= N / 2
    matrices[[0, -1]] *= 2
    qfi_at_q = np.linalg.eigvalsh(matrices)[:, -1]

    tolerance = 1e-9 * np.maximum(1.0, bounds)
    violated = np.any(qfi_at_q[None, :] > bounds + tolerance, axis=1)
    return 1 + int(np.count_nonzero(violated))


def scan_entanglement(J, gamma, Gamma, N, grid_size):
    """在每个网格单元的中心计算纠缠深度下界。"""
    alpha_edges = np.linspace(-1.0, 1.0, grid_size + 1)
    h_edges = np.linspace(0.0, 2.0, grid_size + 1)
    alphas = (alpha_edges[:-1] + alpha_edges[1:]) / 2
    fields = (h_edges[:-1] + h_edges[1:]) / 2
    bounds = weighted_bounds(N)
    depth = np.empty((grid_size, grid_size), dtype=int)

    for i, h in enumerate(fields):
        for j, alpha in enumerate(alphas):
            state = momentum_state(J, gamma, Gamma, alpha, h, N)
            depth[i, j] = certified_depth(spin_correlations(*state), bounds)

        if (i + 1) % max(1, grid_size // 10) == 0 or i + 1 == grid_size:
            print(f"纠缠相图进度 {i + 1}/{grid_size}", flush=True)

    return alpha_edges, h_edges, depth


def draw_phase_boundaries(ax, J, gamma, Gamma):
    """叠加由准粒子能谱确定的相界。"""
    alpha_min, alpha_max = ax.get_xlim()
    h_min, h_max = ax.get_ylim()
    field = abs(J)
    scale = 4 * Gamma**2
    alpha_c = -(J * gamma)**2 / scale if scale > 0 else -np.inf

    line_style = dict(
        color="white",
        lw=1.05,
        zorder=3,
        path_effects=[
            patheffects.Stroke(linewidth=1.9, foreground="#243548"),
            patheffects.Normal(),
        ],
    )

    if alpha_c < alpha_max and h_min < field < h_max:
        ax.plot([max(alpha_c, alpha_min), alpha_max], [field, field], **line_style)

    if alpha_min < alpha_c < alpha_max and field > h_min:
        ax.plot([alpha_c, alpha_c], [h_min, min(field, h_max)], **line_style)

    if scale > 0 and alpha_c > alpha_min:
        start = max(alpha_min, alpha_c + (field**2 - h_max**2) / scale)
        stop = min(alpha_c, alpha_max)
        if start < stop:
            alphas = np.linspace(start, stop, 300)
            boundary = np.sqrt(field**2 + scale * (alpha_c - alphas))
            ax.plot(alphas, boundary, **line_style)

    if alpha_min < alpha_c < alpha_max and h_min < field < h_max:
        names = (
            ("Spiral", (alpha_min + alpha_c) / 2, 0.58 * field),
            ("AFM", (alpha_c + alpha_max) / 2, 0.58 * field),
            ("PM", (alpha_c + alpha_max) / 2, (field + h_max) / 2),
        )
        for name, alpha, h in names:
            ax.text(
                alpha, h, name, ha="center", va="center", color="white",
                fontsize=13, fontweight="semibold", zorder=4,
                path_effects=[
                    patheffects.withStroke(linewidth=2, foreground="#243548")
                ],
            )


def plot_entanglement(alpha_edges, h_edges, depth, J, gamma, Gamma, N):
    max_depth = int(depth.max())
    cmap = plt.get_cmap("viridis", max_depth)
    norm = BoundaryNorm(np.arange(0.5, max_depth + 1.5), cmap.N)

    fig, ax = plt.subplots(figsize=(8.4, 6.2), layout="constrained")
    image = ax.pcolormesh(
        alpha_edges, h_edges, depth, shading="flat", cmap=cmap, norm=norm
    )
    ticks = np.unique(np.rint(np.linspace(1, max_depth, min(max_depth, 10))).astype(int))
    fig.colorbar(
        image, ax=ax, ticks=ticks,
        label=r"Certified entanglement depth lower bound $D_{\rm cert}$",
    )
    ax.set(
        xlim=(alpha_edges[0], alpha_edges[-1]),
        ylim=(h_edges[0], h_edges[-1]),
        xlabel=r"$\alpha$",
        ylabel=r"$h$",
        title=rf"XY–Gamma entanglement depth, $N={N}$",
    )
    draw_phase_boundaries(ax, J, gamma, Gamma)
    return fig


def main():
    parser = argparse.ArgumentParser(description="绘制 XY–Gamma 链的可认证纠缠深度相图")
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--N", "--phase-N", type=int, default=100)
    parser.add_argument("--grid-size", type=int, default=81, help="每个坐标方向的网格数")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="图片保存路径")
    args = parser.parse_args()

    if args.N < 2 or args.N % 2:
        parser.error("--N 必须是大于等于 2 的偶数")
    if args.grid_size < 2:
        parser.error("--grid-size 必须大于等于 2")

    alpha_edges, h_edges, depth = scan_entanglement(
        args.J, args.gamma, args.Gamma, args.N, args.grid_size
    )
    fig = plot_entanglement(
        alpha_edges, h_edges, depth, args.J, args.gamma, args.Gamma, args.N
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"纠缠深度相图已保存至 {args.output}")
    plt.show()


if __name__ == "__main__":
    main()


