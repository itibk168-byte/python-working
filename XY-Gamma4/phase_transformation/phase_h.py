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
    parser.add_argument("--alpha", type=float, default=-0.5)
    parser.add_argument("--N", type=int, nargs="+", default=[70, 80, 90, 100])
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

    J, gamma, Gamma, alpha = args.J, args.gamma, args.Gamma, args.alpha
    sizes = args.N
    if any(N < 2 or N % 2 for N in sizes):
        parser.error("--N 必须为大于等于 2 的偶数")

    h_c = np.sqrt(1 - gamma ** 2 - 4 * alpha * Gamma ** 2)
    h_grid = np.linspace(h_c - 0.3, h_c + 0.1, 101)

    F_max = np.empty((len(sizes), len(h_grid)), dtype=float)

    for i, size in enumerate(sizes):
        weights = qfi_weights(size)
        for j, h in enumerate(h_grid):
            F_max[i, j] = f_max(J, gamma, Gamma, alpha, h, size, weights)

    dF_dh = np.gradient(F_max, h_grid, axis=1, edge_order=2)

    fig, axes = plt.subplots(2,1, figsize=(8, 12))

    for size, derivative in zip(sizes, dF_dh):
        axes[0].plot(h_grid, abs(derivative), label=fr"$N={size}$")
    axes[0].set_xlabel(r"$h$")
    axes[0].set_ylabel(r"$|\partial F_Q^{\mathrm{opt}}/\partial h|$")
    axes[0].legend(frameon=False)

    size_N = np.arange(32, 128, 12)
    fields = (h_c - 0.4, h_c, h_c + 0.4)
    qfi_scaling = np.empty((len(fields), len(size_N)), dtype=float)

    for i, size in enumerate(size_N):
        weights = qfi_weights(size)
        for j, h in enumerate(fields):
            qfi_scaling[j, i] = f_max(J, gamma, Gamma, alpha, h, size, weights)

    for h, values in zip(fields, qfi_scaling):
        axes[1].plot(np.log(size_N), np.log(values), "-o", label=fr"$h={h:g}$")

    axes[1].set_xlabel(r"$\ln N$")
    axes[1].set_ylabel(r"$\ln F_Q^{\mathrm{opt}}$")
    axes[1].legend(frameon=False)


    output_path = Path(r"D:\python-code\python-working\XY-Gamma4\phase_transformation/phase_h_alpha__0.5.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()