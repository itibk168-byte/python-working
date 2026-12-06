"""用 Jordan–Wigner、Bogoliubov 和 Wick–Pfaffian 计算 XY–Gamma 链自旋关联。"""

import argparse
from pathlib import Path

import numpy as np


def momentum_contractions(N, J, gamma, Gamma, alpha, h, enforce_parity):
    """返回偶扇区动量 k、准粒子占据 f_k 和物理费米子收缩 n_k、p_k。"""
    if N < 2 or N % 2:
        raise ValueError("N 必须是大于等于 2 的偶数。")
    if not np.isfinite([J, gamma, Gamma, alpha, h]).all():
        raise ValueError("模型参数必须是有限实数。")

    k = (2 * np.pi / N) * (np.arange(N) - (N - 1) / 2)
    a, g, d = J * gamma, Gamma * (1 + alpha), Gamma * (1 - alpha)
    xi = J * np.cos(k) - h
    delta = (-g + 1j * a) * np.sin(k)
    energy = np.hypot(xi, abs(delta))
    epsilon = 2 * (energy + d * np.sin(k))

    f_k = (epsilon < 0).astype(int)
    if enforce_parity and f_k.sum() % 2:
        least_cost = np.argmin(abs(epsilon))
        f_k[least_cost] = 1 - f_k[least_cost]

    R_k = 1 - f_k - f_k[::-1]
    D_k = f_k - f_k[::-1]
    # E_k=0 时选取 u_k=1、v_k=0 的基底。
    xi_over_E = np.divide(xi, energy, out=np.ones_like(xi), where=energy > 0)
    delta_over_E = np.divide(delta, energy, out=np.zeros_like(delta), where=energy > 0)
    n_k = (1 + D_k - R_k * xi_over_E) / 2
    p_k = R_k * delta_over_E / 2
    return k, f_k, n_k, p_k


def real_space_contractions(k, n_k, p_k, r_max):
    """用式 (8) 的离散傅里叶和计算 0≤r≤r_max 的 G_r、P_r。"""
    r = np.arange(r_max + 1)
    phase = np.exp(1j * k[0] * r)
    G = phase * np.fft.ifft(n_k)[: r_max + 1]
    P = phase.conj() * np.fft.fft(p_k)[: r_max + 1] / k.size
    return G, P


def wick_matrix(G, P):
    """把所有 Wick 收缩写入按 A_0、B_0、A_1、B_1、… 排列的反对称矩阵。"""
    sites = np.arange(G.size)
    distance = sites[None, :] - sites[:, None]
    separation = abs(distance)
    gp = np.where(distance >= 0, G[separation], G[separation].conj())
    gm = gp.T
    pair = np.sign(distance) * P[separation]
    identity = np.eye(G.size)

    size = 2 * G.size
    matrix = np.empty((size, size), dtype=complex)
    matrix[0::2, 0::2] = identity + gp - gm + pair - pair.conj()
    matrix[0::2, 1::2] = identity - gp - gm - pair - pair.conj()
    matrix[1::2, 0::2] = -identity + gp + gm - pair - pair.conj()
    matrix[1::2, 1::2] = -identity - gp + gm + pair - pair.conj()
    upper = np.triu(matrix, 1)
    return upper - upper.T


def pfaffian(matrix):
    """用带主元选择的反对称消元计算复数 Pfaffian。"""
    work = matrix.copy()
    result = 1.0 + 0.0j
    for i in range(0, work.shape[0], 2):
        j = i + 1 + np.argmax(abs(work[i, i + 1 :]))
        if work[i, j] == 0:
            return 0.0j
        if j != i + 1:
            work[[i + 1, j], :] = work[[j, i + 1], :]
            work[:, [i + 1, j]] = work[:, [j, i + 1]]
            result = -result

        pivot = work[i, i + 1]
        result *= pivot
        x = work[i, i + 2 :]
        y = work[i + 1, i + 2 :]
        work[i + 2 :, i + 2 :] += (np.outer(y, x) - np.outer(x, y)) / pivot
    return result


def spin_correlations(N, r_max, J, gamma, Gamma, alpha, h, enforce_parity=False):
    """返回 C[r, a, b] 和填充的准粒子数，a、b 按 x、y、z 排列。"""
    if not 1 <= r_max <= N // 2:
        raise ValueError("r_max 必须满足 1 ≤ r_max ≤ N/2。")
    k, f_k, n_k, p_k = momentum_contractions(N, J, gamma, Gamma, alpha, h, enforce_parity)
    G, P = real_space_contractions(k, n_k, p_k, r_max)
    matrix = wick_matrix(G, P)

    C = np.zeros((r_max + 1, 3, 3))
    mz = 1 - 2 * G[0].real
    C[0] = np.diag([1, 1, 1 - mz**2])
    C[1:, 2, 2] = 4 * (abs(P[1:])**2 - abs(G[1:])**2)
    for r in range(1, r_max + 1):
        # 中间的 A_1B_1 … A_(r-1)B_(r-1) 在四个自旋串中通用。
        middle = list(range(2, 2 * r))
        strings = (
            [1, *middle, 2 * r],
            [0, *middle, 2 * r + 1],
            [1, *middle, 2 * r + 1],
            [0, *middle, 2 * r],
        )
        values = np.array([
            factor * pfaffian(matrix[np.ix_(indices, indices)])
            for factor, indices in zip((1, -1, 1j, 1j), strings)
        ])
        if np.max(abs(values.imag)) > 1e-9:
            raise ArithmeticError(f"r={r} 的横向 Pauli 期望值出现异常虚部。")
        xx, yy, xy, yx = values.real
        C[r, 0, 0], C[r, 1, 1] = xx, yy
        C[r, 0, 1] = C[r, 1, 0] = (xy + yx) / 2
    return C, int(f_k.sum())


def plot_correlations(C, caption, out_dir):
    """画出九个分量的 r≥1 曲线，并导出 PDF 和 PNG。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    r = np.arange(1, len(C))
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 5.5), sharex=True, layout="constrained")
    for (a, b), ax in np.ndenumerate(axes):
        component = C[1:, a, b]
        ax.axhline(0, color="#CFD7DF", linewidth=0.7, zorder=0)
        ax.plot(r, component, color="#1D627C", linewidth=0.9, marker="o", markersize=2)
        ax.set_title(fr"$C_{{{'xyz'[a]}{'xyz'[b]}}}(r)$", loc="left")
        ax.set(xlim=(0.5, r[-1] + 0.5))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        if np.any(component):
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        else:
            ax.set(ylim=(-0.05, 0.05), yticks=[0])

    fig.suptitle(caption)
    fig.supxlabel(r"Site separation $r$")
    fig.savefig(out_dir / "xy_gamma_correlations.pdf")
    fig.savefig(out_dir / "xy_gamma_correlations.png", dpi=300)
    plt.close(fig)


def main():
    """解析命令行参数，写出完整数据和九宫格图。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=2048, help="偶数链长")
    parser.add_argument("--r-max", type=int, default=48, help="最大距离")
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6, help="XY 各向异性 γ")
    parser.add_argument("--Gamma", type=float, default=0.6, help="Gamma 交换 Γ")
    parser.add_argument("--alpha", type=float, default=-0.5)
    parser.add_argument("--h", type=float, default=0.4)
    parser.add_argument("--enforce-parity", action="store_true", help="显式修正偶扇区的准粒子数")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    C, occupied = spin_correlations(
        args.N, args.r_max, args.J, args.gamma, args.Gamma, args.alpha, args.h, args.enforce_parity
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    columns = ",".join(f"C_{a}{b}" for a in "xyz" for b in "xyz")
    data = np.column_stack((np.arange(len(C)), C.reshape(len(C), 9)))
    np.savetxt(
        args.out_dir / "xy_gamma_correlations.csv", data, delimiter=",",
        header=f"r,{columns}", comments="", fmt=["%d"] + ["%.16g"] * 9,
    )

    caption = (
        fr"$N={args.N},\ J={args.J:g},\ \gamma={args.gamma:g},\ "
        fr"\Gamma={args.Gamma:g},\ \alpha={args.alpha:g},\ h={args.h:g}$"
    )
    plot_correlations(C, caption, args.out_dir)
    print(f"f_k 占据数为 {occupied}，结果保存在 {args.out_dir.resolve()}")
    if occupied % 2:
        print("当前负能填充为奇数。可加 --enforce-parity 得到严格的有限链偶宇称结果。")


if __name__ == "__main__":
    main()
