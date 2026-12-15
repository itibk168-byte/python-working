"""计算三组参数的 C_ab(r)，并分别导出 CSV。"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COMPONENTS = tuple(a + b for a in "xyz" for b in "xyz")


def f(J, gamma, Gamma, alpha, h, N):
    """计算基态所属宇称、基态能量、动量、能谱及准粒子占据。"""
    if N % 2 == 1:
        raise ValueError("N must be even.")

    k_e = 2 * np.pi * np.linspace(-(N - 1) / 2, (N - 1) / 2, N) / N
    k_o = 2 * np.pi * np.linspace(-(N - 2) / 2, N / 2, N) / N

    epsilon_ke = 2 * Gamma * (1 - alpha) * np.sin(k_e) + 2 * np.sqrt(
        (J * np.cos(k_e) - h) ** 2
        + (J**2 * gamma**2 + Gamma**2 * (alpha + 1) ** 2) * np.sin(k_e) ** 2
    )
    epsilon_ko = 2 * Gamma * (1 - alpha) * np.sin(k_o) + 2 * np.sqrt(
        (J * np.cos(k_o) - h) ** 2
        + (J**2 * gamma**2 + Gamma**2 * (alpha + 1) ** 2) * np.sin(k_o) ** 2
    )

    # 奇宇称空间的 k=0 和 k=π 模式单独处理。
    epsilon_ko[int(N / 2 - 1)] = 2 * (J - h)
    epsilon_ko[int(N - 1)] = -2 * (J + h)

    candidates = []
    for parity, pair, k, epsilon in (
        (0, "even", k_e, epsilon_ke),
        (1, "odd", k_o, epsilon_ko),
    ):
        f_k = (epsilon < 0).astype(int)
        flag = f_k.sum() % 2 != parity
        if flag:
            idx = np.argmin(np.abs(epsilon))
            f_k[idx] = 1 - f_k[idx]

        E0 = np.dot(epsilon, f_k - 0.5)
        candidates.append((E0, pair, flag, k, epsilon, f_k))

    E0, pair, flag, k, epsilon, f_k = min(
        candidates, key=lambda item: item[0]
    )
    return pair, flag, E0, k, epsilon, f_k, int(f_k.sum())


def nk(f_k, u_k, v_k, pair):
    if pair == "odd":
        f_minus = np.roll(f_k[::-1], -1)
    else:
        f_minus = f_k[::-1]

    n_k = u_k**2 * f_k + np.abs(v_k)**2 * (1 - f_minus)
    p_k = u_k * v_k * (1 - f_k - f_minus)
    return n_k, p_k


def Gr(n_k, p_k, k, r, N):
    """计算距离 r 对应的 G_r 和 P_r。"""
    G_r = np.sum(np.exp(1j * k * r) * n_k) / N
    P_r = np.sum(np.exp(-1j * k * r) * p_k) / N
    return G_r, P_r


def two_majorana(G_r, P_r, G__r):
    """由 G_r、P_r 和 G_{-r} 计算四个 Majorana 收缩。"""
    AA_r = G_r - G__r + P_r - P_r.conj()
    AB_r = -G_r - G__r - P_r - P_r.conj()
    BA_r = G_r + G__r - P_r - P_r.conj()
    BB_r = -G_r + G__r + P_r - P_r.conj()
    return AA_r, AB_r, BA_r, BB_r


def Pfaffian_metrix(ops, contractions):
    """根据算符序列和收缩值构建反对称矩阵。"""
    matrix = np.zeros((len(ops), len(ops)), dtype=complex)
    for i, (site_i, type_i) in enumerate(ops):
        for j in range(i + 1, len(ops)):
            site_j, type_j = ops[j]
            value = contractions[site_j - site_i, type_i, type_j]
            matrix[i, j] = value
            matrix[j, i] = -value
    return matrix


def pfaffian(matrix):
    """计算偶数阶反对称矩阵的 Pfaffian。"""
    if np.iscomplexobj(matrix):
        dtype = complex
    else:
        dtype = float

    M = np.array(matrix, dtype=dtype, copy=True)

    if M.ndim != 2:
        raise ValueError("输入矩阵必须是二维的")
    if M.shape[0] != M.shape[1]:
        raise ValueError("输入矩阵必须是方阵")
    if not np.allclose(M.T, -M, atol=1e-14, rtol=1e-12):
        raise ValueError("输入矩阵必须是反对称的")
    if not np.isfinite(M).all():
        raise ValueError("输入矩阵必须是有限的")
    if M.shape[0] % 2 != 0:
        raise ValueError("输入矩阵必须是偶数阶的")

    M = 0.5 * (M - M.T)
    n = M.shape[0]
    pf = dtype(1)

    for i in range(0, n, 2):
        j = i + 1 + np.argmax(np.abs(M[i, i + 1:]))
        if M[i, j] == 0:
            return dtype(0)

        if j != i + 1:
            M[[i + 1, j], :] = M[[j, i + 1], :]
            M[:, [i + 1, j]] = M[:, [j, i + 1]]
            pf = -pf

        p = M[i, i + 1]
        pf *= p

        u = M[i, i + 2:]
        v = M[i + 1, i + 2:]
        M[i + 2:, i + 2:] += (np.outer(v, u) - np.outer(u, v)) / p

    return pf


def spin_correlations(n_k, p_k, k):
    A, B = 0, 1
    N = len(k)
    mz = 1 - 2 * np.mean(n_k)

    contractions = np.empty((N, 2, 2), dtype=complex)
    contractions[0] = [[1, mz], [-mz, -1]]

    correlations = np.empty((9, N), dtype=complex)
    Cxx, Cxy, Cxz, Cyx, Cyy, Cyz, Czx, Czy, Czz = correlations
    correlations[:, 0] = [1, 0, 0, 0, 1, 0, 0, 0, 1 - mz**2]

    for r in range(1, N):
        G_r, P_r = Gr(n_k, p_k, k, r, N)
        aa, ab, ba, bb = two_majorana(G_r, P_r, G_r.conj())
        contractions[r] = [[aa, ab], [ba, bb]]
        Czz[r] = 4 * (abs(P_r)**2 - abs(G_r)**2)

    def wick(ops):
        matrix = Pfaffian_metrix(ops, contractions)
        if len(ops) % 2:
            matrix = np.pad(matrix, ((1, 0), (1, 0)), mode="constant")
        return pfaffian(matrix)

    for r in range(1, N):
        string = [(l, t) for l in range(1, r) for t in (A, B)]
        Cxx[r] = wick([(0, B), *string, (r, A)])
        Cyy[r] = -wick([(0, A), *string, (r, B)])
        xy = wick([(0, B), *string, (r, B)])
        yx = wick([(0, A), *string, (r, A)])
        Cxy[r] = 0.5j * (xy + yx)
        Cyx[r] = 0.5j * (yx + xy)

    for r in range(1, N):
        prefix_j_without_i = [(l, t) for l in range(1, r) for t in (A, B)]

        xz = wick([(0, A), (r, A), (r, B)])
        yz = 1j * wick([(0, B), (r, A), (r, B)])
        zx = wick([*prefix_j_without_i, (r, A)])
        zy = 1j * wick([*prefix_j_without_i, (r, B)])

        Cxz[r] = Czx[r] = 0.5 * (xz + zx)
        Cyz[r] = Czy[r] = 0.5 * (yz + zy)

    return tuple(np.real_if_close(c) for c in correlations)


def compute_cab(J, gamma, Gamma, h, alpha, N):
    """用一组标量 h、alpha 计算九个关联函数。"""
    pair, _, _, k, _, f_k, _ = f(J, gamma, Gamma, alpha, h, N)

    a_k = J * np.cos(k) - h
    b_k = (-Gamma * (alpha + 1) + 1j * J * gamma) * np.sin(k)
    R_k = np.sqrt(a_k**2 + np.abs(b_k)**2)

    if pair == "even":
        u_k = np.sqrt((R_k + a_k) / (2 * R_k))
        v_k = b_k / np.sqrt(2 * R_k * (R_k + a_k))
    else:
        a_k[int(N / 2 - 1)] = b_k[int(N / 2 - 1)] = R_k[int(N / 2 - 1)] = 1
        a_k[int(N - 1)] = b_k[int(N - 1)] = R_k[int(N - 1)] = 1

        u_k = np.sqrt((R_k + a_k) / (2 * R_k))
        v_k = b_k / np.sqrt(2 * R_k * (R_k + a_k))

        u_k[int(N / 2 - 1)] = 1
        v_k[int(N / 2 - 1)] = 0
        u_k[int(N - 1)] = 1
        v_k[int(N - 1)] = 0

    n_k, p_k = nk(f_k, u_k, v_k, pair)
    Cab = np.asarray(spin_correlations(n_k, p_k, k))
    if np.iscomplexobj(Cab):
        raise ValueError(f"h={h}, alpha={alpha} 时 Cab 含有明显的虚部。")
    return Cab


def save_cab_csv(Cab, path):
    """导出 r=0 到 N-1 的原始关联函数。"""
    header = ["r", *(f"C_{component}" for component in COMPONENTS)]

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for r, values in enumerate(Cab.T):
            writer.writerow([r, *values])


def plot_cab(Cab, h, alpha):
    """绘制一组参数对应的九宫格。"""
    Cab_plot = np.concatenate((Cab, Cab[:, :1]), axis=1)
    r = np.arange(Cab_plot.shape[1])

    fig, axes = plt.subplots(
        3, 3, figsize=(16, 9), sharex=True, layout="constrained"
    )
    fig.suptitle(rf"$h={h},\quad \alpha={alpha}$", fontsize=16)

    for ax, label, values in zip(axes.flat, COMPONENTS, Cab_plot):
        color = "#00647D" if label[0] == label[1] else "#A34830"
        ax.plot(r, values, color=color, linewidth=2)
        ax.set_title(rf"$C_{{{label}}}(r)$")
        ax.margins(y=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)

    for ax in axes[-1]:
        ax.set_xlabel(r"$r$")

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument(
        "--h",
        type=float,
        nargs=3,
        default=(0.4, 0.4, 1.4),
        metavar=("H1", "H2", "H3"),
        help="三个参数点的 h 值",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        nargs=3,
        default=(-0.5, 0.5, 0.5),
        metavar=("A1", "A2", "A3"),
        help="与 h 按顺序配对的三个 alpha 值",
    )
    parser.add_argument("--N", type=int, default=100)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"D:\python-code\python-working\XY-Gamma3\C_ab\Cab_num"),
        help="CSV 和可选 PNG 的保存目录（默认：%(default)s）",
    )
    parser.add_argument(
        "--save-figures", action="store_true", help="同时保存三张 PNG"
    )
    parser.add_argument("--no-show", action="store_true", help="跳过绘图窗口")
    args = parser.parse_args()

    if args.N < 2 or args.N % 2:
        parser.error("--N 必须是大于等于 2 的偶数。")

    points = list(zip(args.h, args.alpha))
    if not np.isfinite(points).all():
        parser.error("--h 和 --alpha 的分量必须是有限实数。")
    if len(set(points)) != len(points):
        parser.error("三个 (h, alpha) 参数点必须不同。")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, (h, alpha) in enumerate(points, start=1):
        Cab = compute_cab(args.J, args.gamma, args.Gamma, h, alpha, args.N)

        csv_path = output_dir / f"Cab_point_{index}.csv"
        save_cab_csv(Cab, csv_path)
        print(f"h={h}, alpha={alpha} → {csv_path}")

        if args.save_figures or not args.no_show:
            fig = plot_cab(Cab, h, alpha)
            if args.save_figures:
                image_path = output_dir / f"Cab_point_{index}.png"
                fig.savefig(image_path, dpi=200)
                print(f"h={h}, alpha={alpha} → {image_path}")
            if args.no_show:
                plt.close(fig)

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()