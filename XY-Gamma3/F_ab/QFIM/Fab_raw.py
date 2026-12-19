"""计算原始 F_ab(q)，默认输出 a、b、c 三组参数对应的叠加图。"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

DEFAULT_OUTPUT_DIR = Path(r"D:\软件\PyCharm warehouse\python-working\XY-Gamma3\F_ab\QFIM")
PARAMETER_POINTS = (
    ("a", -0.5, np.sqrt(1.36)),
    ("b", -0.25, 1),
    ("c", 0.5, 1),
)

def f(J,gamma,Gamma,alpha,h,N):
    """
    输入模型参数和粒子数，返回宇称空间，宇称是否修正，基态能量，k的取值，能谱，准粒子的占据分布,Bogoliubov准粒子的占据数量
    pair = 1对应奇宇称空间，pair=0对应偶宇称空间
    :param J:
    :param gamma:
    :param Gamma:
    :param alpha:
    :param h:
    :param N:
    :return:返回的f_k是一个N维向量
    """
    if N % 2 == 1:
        raise ValueError("N must be even.")


    # 定义奇宇称和偶宇称的动量取值
    k_e = 2 * np.pi * np.linspace(-(N-1)/2,(N-1)/2,N) / N
    k_o = 2 * np.pi * np.linspace(-(N-2)/2,N/2,N) / N

    # 定义能谱
    epsilon_ke = 2 * Gamma * (1 - alpha) * np.sin(k_e) + 2 * np.sqrt((J * np.cos(k_e) - h) ** 2 + (J ** 2 * gamma ** 2 + Gamma ** 2 * (alpha + 1) ** 2) * np.sin(k_e) ** 2)
    epsilon_ko = 2 * Gamma * (1 - alpha) * np.sin(k_o) + 2 * np.sqrt((J * np.cos(k_o) - h) ** 2 + (J ** 2 * gamma ** 2 + Gamma ** 2 * (alpha + 1) ** 2) * np.sin(k_o) ** 2)
    # 奇宇称需要定义单模变换才能有和偶宇称一样的单粒子能谱表达式
    epsilon_ko[int(N / 2 - 1)] = 2 * (J - h)
    epsilon_ko[int(N - 1)] = -2 * (J + h)

    # 偶宇称的基态能量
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

    E0, pair, flag, k, epsilon, f_k = min(candidates, key=lambda item: item[0])
    return pair, flag, E0, k, epsilon, f_k, int(f_k.sum())

def nk(f_k, u_k, v_k, pair):
    if pair == "odd":
        f_minus = np.roll(f_k[::-1], -1)
    else:
        f_minus = f_k[::-1]

    n_k = u_k**2 * f_k + np.abs(v_k)**2 * (1 - f_minus)
    p_k = u_k * v_k * (1 - f_k - f_minus)

    return n_k, p_k

def Gr(n_k,p_k,k,r,N):
    """
    输入n_k,p_k,k,r,N，返回r对应的G_r，P_r
    :param n_k:
    :param p_k:
    :param k:
    :param r:
    :param N:
    :return: 返回的G_r,P_r是单个值
    """
    G_r = np.sum(np.exp(1j * k * r) * n_k) / N
    P_r = np.sum(np.exp(-1j * k * r) * p_k) / N
    return G_r,P_r

def two_majorana(G_r,P_r,G__r):    # G__r表示G_{-r}
    """
    输入G_r,P_r,G__r，返回AA_r,AB_r,BA_r,BB_r
    :param G_r:
    :param P_r:
    :param G__r:
    :return: 返回的AA_r,AB_r,BA_r,BB_r是单个值
    """
    AA_r = G_r - G__r + P_r - P_r.conj()
    AB_r = -G_r - G__r - P_r - P_r.conj()
    BA_r = G_r + G__r - P_r - P_r.conj()
    BB_r = -G_r + G__r + P_r - P_r.conj()
    return AA_r,AB_r,BA_r,BB_r

def Pfaffian_metrix(ops, contractions):
    r"""
    ops 是有序算符列表，每一项是 (格点, 类型)，类型 0 代表 A，类型 1 代表 B。contractions[r, a, b] 存放 \(\langle O_j^a O_{j+r}^b\rangle\)。函数返回一个新的复数矩阵。
    :param ops:
    :param contractions:
    :return:
    """
    matrix = np.zeros((len(ops), len(ops)), dtype=complex)
    for i, (site_i, type_i) in enumerate(ops):
        for j in range(i + 1, len(ops)):
            site_j, type_j = ops[j]
            value = contractions[site_j - site_i, type_i, type_j]
            matrix[i, j] = value
            matrix[j, i] = -value
    return matrix

def pfaffian(matrix):
    """
    输入一个偶数阶的反对称的方阵，返回他的Pfaffian值
    :param matrix: 偶数阶，反对称 M^T = -M，方阵，矩阵元素有限
    :return:
    """

    # 检测输入矩阵是实矩阵还是复矩阵
    if np.iscomplexobj(matrix):
        dtype = complex
    else:
        dtype = float

    M = np.array(matrix, dtype=dtype, copy=True)

    # 检测输入矩阵是否规范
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

    # 确保矩阵M是完全反对称的，或者说去掉输入中容差范围内的反对称误差
    M = 0.5 * (M - M.T)

    # 计算矩阵M的Pfaffian，使用主元相乘的算法，对于一个2^N阶的矩阵，需要把2^(N-1)个主元乘起来
    n = M.shape[0]                  # 矩阵M的阶数
    pf = dtype(1)                   # pf值初始化

    for i in range(0,n,2):                          # n/2次循环，每次乘上一个主元，i表示第 i 行
        j = i + 1 + np.argmax(np.abs(M[i, i + 1:])) # 找当前行绝对值最大的候选主元，j表示第 j 列
        if M[i,j] == 0:
            return dtype(0)                         # 如果有一个主元为0，那么矩阵M的Pfaffian值为0

        if j != i + 1:                              # 如果主元不在 i + 1 的位置，那么需要把第 i + 1， j 行列都交换
            M[[i + 1, j], :] = M[[j, i + 1], :]     # 交换对应的两行
            M[:, [i + 1, j]] = M[:, [j, i + 1]]     # 同步交换对应的两列
            pf = -pf                                # 一次指标交换使 Pfaffian 变号

        p = M[i, i + 1]                             # p是当前主元
        pf *= p                                     # 乘上主元

        # 更新余块
        u = M[i, i + 2:]                            # 取第一行与余块的耦合
        v = M[i + 1, i + 2:]                        # 取第二行与余块的耦合
        M[i + 2:, i + 2:] += (np.outer(v, u) - np.outer(u, v)) / p      # 更新余块 C
    return pf

def spin_correlations(n_k, p_k, k):
    A, B = 0, 1
    N = len(k)
    mz = 1 - 2 * np.mean(n_k)

    contractions = np.empty((N, 2, 2), dtype=complex)
    contractions[0] = [[1, mz], [-mz, -1]]

    correlations = np.empty((9, N), dtype=complex)
    Cxx, Cxy, Cxz, Cyx, Cyy, Cyz, Czx, Czy, Czz = correlations
    Cxx[0], Cxy[0], Cxz[0], Cyx[0], Cyy[0], Cyz[0], Czx[0], Czy[0], Czz[0] = 1, 0, 0, 0, 1, 0, 0, 0, 1 - mz**2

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

def form_factors(Cab, q):
    q = np.atleast_1d(np.asarray(q, dtype=float))
    N = Cab.shape[1]
    r = np.arange(N)
    m = N - r
    T = np.empty((q.size, N), dtype=float)

    general = (q != 0) & (q != np.pi)
    k = q[general, None]
    T[general] = (
        0.5 * m * np.cos(k * r)
        + np.sin(k * m) * np.cos((N + 1) * k) / (2 * np.sin(k))
    )
    T[q == 0] = m
    T[q == np.pi] = m * (-1)**r

    T[:, 1:] *= 2
    return Cab @ T.T

def ground_state_correlations(J, gamma, Gamma, alpha, h, N):
    pair, _, _, k, _, f_k, _ = f(J, gamma, Gamma, alpha, h, N)
    # 根据模型的不同写入不同的u_k,v_k，并且如果宇称空间是奇宇称的话需要考虑单模变换
    a_k = J * np.cos(k) - h
    b_k = (-Gamma * (alpha + 1) + 1j * J * gamma) * np.sin(k)
    R_k = np.sqrt(a_k ** 2 + np.abs(b_k) ** 2)
    if pair == "even":
        u_k = np.sqrt((R_k + a_k) / (2 * R_k))
        v_k = b_k / np.sqrt(2 * R_k * (R_k + a_k))
    else:
        a_k[N // 2 - 1] = b_k[N // 2 - 1] = R_k[N // 2 - 1] = 1
        a_k[N - 1] = b_k[N - 1] = R_k[N - 1] = 1
        u_k = np.sqrt((R_k + a_k) / (2 * R_k))
        v_k = b_k / np.sqrt(2 * R_k * (R_k + a_k))
        u_k[N // 2 - 1] = 1
        v_k[N // 2 - 1] = 0
        u_k[N - 1] = 1
        v_k[N - 1] = 0
    n_k, p_k = nk(f_k, u_k, v_k, pair)

    Cab = np.asarray(spin_correlations(n_k, p_k, k))
    if np.iscomplexobj(Cab):
        raise ValueError("Cab 含有明显的虚部，请检查关联函数计算。")
    return Cab

def plot_grids(Cab, q_over_pi, Fab, labels):
    Cab_plot = np.concatenate((Cab, Cab[:, :1]), axis=1)
    r = np.arange(Cab_plot.shape[1])

    fig, axes = plt.subplots(
        3, 3, figsize=(16, 9), sharex=True, layout="constrained"
    )

    for ax, label, values in zip(axes.flat, labels, Cab_plot):
        color = "#00647D" if label[0] == label[1] else "#A34830"
        ax.plot(r, values, color=color, linewidth=2)
        ax.set_title(rf"$C_{{{label}}}(r)$")
        ax.margins(y=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)

    for ax in axes[-1]:
        ax.set_xlabel(r"$r$")

    fig_f, axes_f = plt.subplots(
        3, 3, figsize=(13, 8), sharex=True, layout="constrained"
    )
    fig_f.canvas.manager.set_window_title("Fab(q) - 3 x 3")
    for ax, label, values in zip(axes_f.flat, labels, Fab):
        ax.plot(q_over_pi, values, color="#1f77b4", linewidth=1.7)
        ax.set_title(rf"$F_{{{label}}}(q)$")
        ax.set_xlim(0, 1)
        ax.grid(axis="y", alpha=0.2)

    for ax in axes_f[-1]:
        ax.set_xlabel(r"$q/\pi$")
    return fig_f

def plot_overlay(q_over_pi, Fab, labels):
    fig_overlay, ax_overlay = plt.subplots(figsize=(10, 6), layout="constrained")
    fig_overlay.canvas.manager.set_window_title("Fab(q) - overlay")
    colors = (
        "#1f77b4", "#9467bd", "#8c564b",
        "#ff7f0e", "#2ca02c", "#e377c2",
        "#7f7f7f", "#137c80", "#d62728",
    )
    markers = {"xy": "o", "xz": "s", "yx": "^", "yz": "v", "zx": "D", "zy": "P"}
    for index, (label, values, color) in enumerate(zip(labels, Fab, colors)):
        # 错开非对角分量的标记，便于辨认数值重合的曲线。
        ax_overlay.plot(
            q_over_pi,
            values,
            color=color,
            linewidth=1.8,
            marker=markers.get(label),
            markersize=4.2,
            markevery=(index * 5, 50),
            label=rf"$F_{{{label}}}$",
        )

    ax_overlay.set(xlim=(0, 1), xlabel=r"$q/\pi$", ylabel=r"$F_{ab}(q)$")
    ax_overlay.spines[["top", "right"]].set_visible(False)
    ax_overlay.grid(axis="y", alpha=0.2)
    fig_overlay.get_layout_engine().set(rect=(0, 0, 1, 0.88))
    handles, legend_labels = ax_overlay.get_legend_handles_labels()
    fig_overlay.legend(handles, legend_labels, loc="upper center", ncols=5, frameon=False)
    return fig_overlay

def save_overlay_composite(panel_paths, output_path):
    dpi = 300
    panels = []
    for label, path in panel_paths:
        with Image.open(path) as image:
            panels.append((label, np.asarray(image.convert("RGB"))))

    height, width = panels[0][1].shape[:2]
    total_width = width * len(panels)
    figure = Figure(figsize=(total_width / dpi, height / dpi), dpi=dpi, facecolor="white")
    FigureCanvasAgg(figure)

    for index, (label, pixels) in enumerate(panels):
        offset = index * width
        figure.figimage(pixels, xo=offset, yo=0, origin="upper", zorder=0)
        figure.text(
            (offset + 54) / total_width,
            1 - 35 / height,
            f"({label})",
            ha="left",
            va="top",
            fontsize=12,
            fontweight="bold",
            zorder=2,
        )

    figure.savefig(output_path, dpi=dpi)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, help="单点模式的 alpha，默认取 -0.5")
    parser.add_argument("--h", type=float, help="单点模式的 h，默认取 0.4")
    parser.add_argument("--N", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--combine", action="store_true", help="另外保存 a、b、c 横排合图")
    parser.add_argument("--no-show", action="store_true", help="保存图片后退出，不打开绘图窗口")
    args = parser.parse_args()
    if args.N < 2 or args.N % 2:
        parser.error("--N 必须是正偶数。")

    single_point = args.alpha is not None or args.h is not None
    if args.combine and single_point:
        parser.error("--combine 使用 PARAMETER_POINTS 中的三组参数，请省略 --alpha 和 --h。")

    points = PARAMETER_POINTS
    if single_point:
        _, default_alpha, default_h = PARAMETER_POINTS[0]
        alpha = default_alpha if args.alpha is None else args.alpha
        h = default_h if args.h is None else args.h
        points = (("", alpha, h),)

    q_grid = np.linspace(0.0, np.pi, 401)
    q_over_pi = q_grid / np.pi
    labels = [a + b for a in "xyz" for b in "xyz"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel_paths = []
    for panel, alpha, h in points:
        Cab = ground_state_correlations(args.J, args.gamma, args.Gamma, alpha, h, args.N)
        Fab = form_factors(Cab, q_grid)
        figures = []
        if single_point:
            figures.append((plot_grids(Cab, q_over_pi, Fab, labels), "Fab_q_grid.png"))
        overlay_name = "Fab_q_overlay.png" if single_point else f"Fab_q_overlay_{panel}.png"
        figures.append((plot_overlay(q_over_pi, Fab, labels), overlay_name))
        for figure, filename in figures:
            output_path = args.output_dir / filename
            figure.savefig(output_path, dpi=300)
            print(f"已保存图片：{output_path}")
        if args.combine:
            panel_paths.append((panel, args.output_dir / overlay_name))

    if args.combine:
        output_path = args.output_dir / "Fab_q_overlay_abc.png"
        save_overlay_composite(panel_paths, output_path)
        print(f"已保存图片：{output_path}")

    if not args.no_show:
        plt.show()

if __name__ == "__main__":
    main()
