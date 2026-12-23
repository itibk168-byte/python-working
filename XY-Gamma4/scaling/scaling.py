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

def qfi_weights(N):
    r = np.arange(N)
    length = N - r
    q = np.linspace(0, np.pi, N // 2 + 1)
    q_mid = q[1:-1, None]

    weights = np.empty((q.size, N))
    weights[0] = length
    weights[-1] = length * (-1)**r
    weights[1:-1] = 0.5 * (
        length * np.cos(q_mid * r) - np.sin(q_mid * r) / np.tan(q_mid)
    )
    weights[:, 1:] *= 2
    return weights

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, nargs="+",default=[-0.5, -0.25, 0.25, 0.25, 0.25, -0.5, -0.25])
    parser.add_argument("--h", type=int, nargs="+", default=[0.4, 0.4, 0.4, 1.0, 1.2 , np.sqrt(1.36), 1.0])
    parser.add_argument("--N", type=int, nargs="+", default=np.arange(40,128,8))
    parser.add_argument("--csv-path", type=Path, help=r"D:\python-code\python-working\XY-Gamma4\scaling")
    args = parser.parse_args()

    def f_max(J, gamma, Gamma, alpha, h, N, weights):
        pair, _, _, k, _, f_k, _ = f(J, gamma, Gamma, alpha, h, N)

        ak = J * np.cos(k) - h
        g = -Gamma * (1 + alpha) + 1j * J * gamma
        half_theta = 0.5 * np.arctan2(abs(g) * np.sin(k), ak)

        if pair == "odd":
            half_theta[[N // 2 - 1, N - 1]] = 0.0

        u_k = np.cos(half_theta)
        v_k = np.exp(1j * np.angle(g)) * np.sin(half_theta)

        n_k, p_k = nk(f_k, u_k, v_k, pair)
        Cxx, Cxy, _, Cyy, Czz = spin_correlations(n_k, p_k, k)
        correlations = np.stack((Cxx, Cxy, Cyy, Czz)).real
        Fxx, Fxy, Fyy, Fzz = correlations @ weights.T

        lambda_xy = 0.5 * (Fxx + Fyy + np.hypot(Fxx - Fyy, 2 * Fxy))
        return np.maximum(lambda_xy, Fzz).max()

    J, gamma, Gamma, alpha_grid, h_grid, N_grid = args.J, args.gamma, args.Gamma, args.alpha, args.h, args.N

    F_max = np.empty((len(h_grid),len(N_grid)), dtype=float)
    for k, N in enumerate(N_grid):
        weights = qfi_weights(N)
        for q, (i, j) in enumerate(zip(alpha_grid, h_grid)):
                F_max[q,k] = f_max(J, gamma, Gamma, i, j, N, weights)

    slope = []
    for q, (i, j) in enumerate(zip(alpha_grid, h_grid)):
        delta_log2F = np.log2(F_max[q,len(N_grid)-1]) - np.log2(F_max[q,0])
        delta_log2N = np.log2(max(N_grid)) - np.log2(min(N_grid))
        slope.append(delta_log2F / delta_log2N)

    fig, ax = plt.subplots()

    ax.plot(np.log2(N_grid), np.log2(F_max[0,:]), "-o", label="Spiral")
    ax.plot(np.log2(N_grid), np.log2(F_max[1, :]), "-o", label="AFM-Spiral")
    ax.plot(np.log2(N_grid), np.log2(F_max[2, :]), "-o", label="AFM")
    ax.plot(np.log2(N_grid), np.log2(F_max[3, :]), "-o", label="AFM-PM")
    ax.plot(np.log2(N_grid), np.log2(F_max[4, :]), "-o", label="PM")
    ax.plot(np.log2(N_grid), np.log2(F_max[5, :]), "-o", label="PM-Spiral")
    ax.plot(np.log2(N_grid), np.log2(F_max[6, :]), "-o", label="AFM-PM-Spiral")
    ax.set_xlabel(r"$\log_2 N$")
    ax.set_ylabel(r"$\log_2 F_Q^{opt}$")
    ax.legend(frameon=False, fontsize="small")

    # 图片保存
    output_path = Path(r"D:\python-code\python-working\XY-Gamma4\scaling\scaling.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 数据保存
    csv_path = args.csv_path or output_path.with_name("scaling_data.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    csv_data = np.column_stack((np.log2(N_grid), np.log2(F_max).T))
    header = (
        "ln_N,Spiral,AFM_Spiral,AFM,"
        "FM_PM,PM,PM_Spiral,AFM_PM_Spiral"
    )

    np.savetxt(csv_path, csv_data, delimiter=",", header=header, comments="", fmt="%.17g")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

if __name__ == "__main__":
    main()