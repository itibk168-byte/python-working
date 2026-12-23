import numpy as np
import argparse
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.collections import PolyCollection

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

    n_k = u_k ** 2 * f_k + np.abs(v_k) ** 2 * (1 - f_minus)
    p_k = u_k * v_k * (1 - f_k - f_minus)
    return n_k, p_k

def Gr(n_k, p_k, k, r, N):
    """计算距离 r 对应的 G_r 和 P_r。"""
    G_r = np.sum(np.exp(1j * k * r) * n_k) / N
    P_r = np.sum(np.exp(-1j * k * r) * p_k) / N
    return G_r, P_r

def two_majorana(G_r, P_r):
    """由 G_r、P_r 和 G_{-r} 计算四个 Majorana 收缩。"""
    AA_r = G_r - G_r.conj() + P_r - P_r.conj()
    AB_r = -G_r - G_r.conj() - P_r - P_r.conj()
    BA_r = G_r + G_r.conj() - P_r - P_r.conj()
    BB_r = -G_r + G_r.conj() + P_r - P_r.conj()
    return AA_r, AB_r, BA_r, BB_r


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


def spin_correlations(n_k, p_k, k):
    A, B = 0, 1
    N = len(k)
    mz = 1 - 2 * np.mean(n_k)

    contractions = np.empty((N, 2, 2), dtype=complex)
    contractions[0] = [[1, mz], [-mz, -1]]

    correlations = np.empty((5, N), dtype=complex)
    Cxx, Cxy, Cyx, Cyy, Czz = correlations
    correlations[:, 0] = [1, 0, 0, 1, 1 - mz ** 2]

    for r in range(1, N):
        G_r, P_r = Gr(n_k, p_k, k, r, N)
        aa, ab, ba, bb = two_majorana(G_r, P_r)
        contractions[r] = [[aa, ab], [ba, bb]]
        Czz[r] = 4 * (abs(P_r) ** 2 - abs(G_r) ** 2)

    def wick(ops):
        matrix = Pfaffian_metrix(ops, contractions)
        return pfaffian(matrix)

    for r in range(1, N):
        string = [(l, t) for l in range(1, r) for t in (A, B)]
        Cxx[r] = wick([(0, B), *string, (r, A)])
        Cyy[r] = -wick([(0, A), *string, (r, B)])
        xy = wick([(0, B), *string, (r, B)])
        yx = wick([(0, A), *string, (r, A)])
        Cxy[r] = 0.5j * (xy + yx)
        Cyx[r] = 0.5j * (yx + xy)

    return tuple(np.real_if_close(c) for c in correlations)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    # parser.add_argument("--alpha", type=float, default=-0.5)
    # parser.add_argument("--h", type=float, default=0.4)
    parser.add_argument("--N", type=int, default=40)
    args = parser.parse_args()

    def f_max(J, gamma, Gamma, alpha, h, N):
        pair, flag, E0, k, epsilon, f_k, f_k_sum = f(J, gamma, Gamma, alpha, h, N)
        ak = J * np.cos(k) - h
        g = -Gamma * (1 + alpha) + 1j * J * gamma
        half_theta = 0.5 * np.arctan2(abs(g) * np.sin(k), ak)
        if pair == "odd":
            half_theta[[N // 2 - 1, N - 1]] = 0.0  # k=0, π

        u_k = np.cos(half_theta)
        v_k = np.exp(1j * np.angle(g)) * np.sin(half_theta)

        n_k, p_k = nk(f_k, u_k, v_k, pair)
        Cxx, Cxy, Cyx, Cyy, Czz = spin_correlations(n_k, p_k, k)

        # Fab
        Fxx_q = []
        Fxy_q = []
        Fyx_q = []
        Fyy_q = []
        Fzz_q = []
        for q in np.linspace(0, np.pi, int(N / 2 + 1)):
            Tr_q = []
            for r in range(0, N):
                Value1 = sum(np.cos(q * j) * np.cos(q * (j + r)) for j in range(1, N - r + 1))
                Tr_q.append(Value1)

            Value_xx = 2 * sum(Cxx * Tr_q) - Cxx[0] * Tr_q[0]
            Fxx_q.append(Value_xx)
            Value_xy = 2 * sum(Cxy * Tr_q) - Cxy[0] * Tr_q[0]
            Fxy_q.append(Value_xy)
            Value_yx = 2 * sum(Cyx * Tr_q) - Cyx[0] * Tr_q[0]
            Fyx_q.append(Value_yx)
            Value_yy = 2 * sum(Cyy * Tr_q) - Cyy[0] * Tr_q[0]
            Fyy_q.append(Value_yy)
            Value_zz = 2 * sum(Czz * Tr_q) - Czz[0] * Tr_q[0]
            Fzz_q.append(Value_zz)

        Fxx_q = np.asarray(Fxx_q, dtype=float)
        Fyy_q = np.asarray(Fyy_q, dtype=float)
        Fxy_q = np.asarray(Fxy_q, dtype=float)
        Fyx_q = np.asarray(Fyx_q, dtype=float)
        Fzz_q = np.asarray(Fzz_q, dtype=float)

        lambda_1 = (Fxx_q + Fyy_q + np.sqrt((Fxx_q - Fyy_q) ** 2 + 4 * Fxy_q ** 2)) / 2
        lambda_2 = (Fxx_q + Fyy_q - np.sqrt((Fxx_q - Fyy_q) ** 2 + 4 * Fxy_q ** 2)) / 2
        lambda_3 = Fzz_q
        F_max = np.maximum.reduce([lambda_1, lambda_2, lambda_3])
        return np.max(F_max)

    J = args.J
    gamma = args.gamma
    Gamma = args.Gamma
    N = args.N
    alpha_edges = np.linspace(-1.0, 1.0, 21)
    h_edges = np.linspace(0.0, 2.0, 21)

    rectangles = []
    values = []

    refine_regions = [
        (-0.4, -0.1, 0.0, 1.2),  # 第一个区域
        ( -0.4, 1, 0.9, 1.1),  # 第二个区域
        (-1.0, -0.25, 1.0, 1.5), # 第三个区域
    ]
    total_rows = len(h_edges) - 1
    for row, (h0, h1) in enumerate(zip(h_edges[:-1], h_edges[1:]), start=1):
        for a0, a1 in zip(alpha_edges[:-1], alpha_edges[1:]):
            a_center = (a0 + a1) / 2
            h_center = (h0 + h1) / 2

            # 根据粗格中心的位置决定是否细分
            refine = any(
                (a_min <= a_center <= a_max)
                and (h_min <= h_center <= h_max)
                for a_min, a_max, h_min, h_max in refine_regions
            )
            subdivisions = 8 if refine else 1

            a_sub = np.linspace(a0, a1, subdivisions + 1)
            h_sub = np.linspace(h0, h1, subdivisions + 1)

            for bottom, top in zip(h_sub[:-1], h_sub[1:]):
                for left, right in zip(a_sub[:-1], a_sub[1:]):
                    alpha = (left + right) / 2
                    h = (bottom + top) / 2
                    values.append(f_max(J, gamma, Gamma, alpha, h, N))
                    rectangles.append([
                        (left, bottom), (right, bottom),
                        (right, top), (left, top),
                    ])
        print(
            f"已完成第 {row}/{total_rows} 行 "
            f"(h={h0:.2f}–{h1:.2f})，累计计算 {len(values)} 个点",
            flush=True,
        )

    fig, ax = plt.subplots(figsize=(8, 6))
    mesh = PolyCollection(rectangles, cmap="viridis", edgecolors="none")
    mesh.set_array(np.asarray(values))
    ax.add_collection(mesh)
    ax.set(xlabel=r"$\alpha$", ylabel=r"$h$",
           xlim=(-1, 1), ylim=(0, 2))
    fig.colorbar(mesh, ax=ax, label=r"$F_Q^{\mathrm{opt}}$")

    h_c = abs(J)
    alpha_c = -(J * gamma)**2 / (4 * Gamma**2)
    line_style = dict(color="white", linestyle="--", linewidth=1.0, zorder=3)

    # AFM–Spiral：竖线
    ax.plot([alpha_c, alpha_c], [0.0, h_c], **line_style)

    # AFM–PM：横线
    ax.plot([alpha_c, 1.0], [h_c, h_c], **line_style)

    # Spiral–PM：左侧曲线
    alpha_curve = np.linspace(-1.0, alpha_c, 200)
    h_curve = np.sqrt(h_c**2 + 4 * Gamma**2 * (alpha_c - alpha_curve))
    ax.plot(alpha_curve, h_curve, **line_style)

    output_path = Path(r"D:\python-code\python-working\XY-Gamma4\phase\phase.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")




if __name__ == "__main__":
    main()