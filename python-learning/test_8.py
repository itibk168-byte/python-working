import numpy as np
from matplotlib import pyplot as plt
from my_package.wick_pfaffian import wick_expectation
import my_package.spin_multibody as spin
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from my_package.spin_majorana import ab_matrices
from my_package.spin_majorana import spin_pair_terms



X, Y, Z = spin.sigma_x, spin.sigma_y, spin.sigma_z


def Hamiltonian(N, J, gamma, Gamma, alpha, h):
    """构造周期自旋链哈密顿量，返回基态能量和基态向量。"""
    dim = 1 << N
    H = sp.csr_matrix((dim, dim), dtype=complex)

    couplings = (
        (J * (1 + gamma) / 2, X, X),
        (J * (1 - gamma) / 2, Y, Y),
        (Gamma, X, Y),
        (Gamma * alpha, Y, X),
    )

    for j in range(1, N + 1):
        k = j % N + 1

        for coefficient, A, B in couplings:
            if j < k:
                operator = spin.two_site_kron(A, j, B, k, N)
            else:
                # 周期边界 N -> 1。调换格点顺序时，算符随格点调换。
                operator = spin.two_site_kron(B, k, A, j, N)

            H += coefficient * operator

        H += h * spin.one_site_kron(Z, j, N)

    energies, states = eigsh(H, k=1, which="SA")
    return energies[0], states[:, 0]

def sig_ab_r(N, J, gamma, Gamma, alpha, h, r):
    e0,psi = Hamiltonian(N, J, gamma, Gamma, alpha, h)

    AB = ab_matrices(N)
    terms = spin_pair_terms(1, 1 + r)

    factor_xx, ops_xx = terms["xx"]
    value_xx = factor_xx * wick_expectation([AB[op] for op in ops_xx], psi)

    factor_xy, ops_xy = terms["xy"]
    value_xy = factor_xy * wick_expectation([AB[op] for op in ops_xy], psi)

    factor_xz, ops_xz = terms["xz"]
    value_xz = factor_xz * wick_expectation([AB[op] for op in ops_xz], psi)

    factor_yx, ops_yx = terms["yx"]
    value_yx = factor_yx * wick_expectation([AB[op] for op in ops_yx], psi)

    factor_yy, ops_yy = terms["yy"]
    value_yy = factor_yy * wick_expectation([AB[op] for op in ops_yy], psi)

    factor_yz, ops_yz = terms["yz"]
    value_yz = factor_yz * wick_expectation([AB[op] for op in ops_yz], psi)

    factor_zx, ops_zx = terms["zx"]
    value_zx = factor_zx * wick_expectation([AB[op] for op in ops_zx], psi)

    factor_zy, ops_zy = terms["zy"]
    value_zy = factor_zy * wick_expectation([AB[op] for op in ops_zy], psi)

    factor_zz, ops_zz = terms["zz"]
    value_zz= factor_zz * wick_expectation([AB[op] for op in ops_zz], psi)

    return {
        "xx": value_xx,
        "xy": value_xy,
        "xz": value_xz,

        "yx": value_yx,
        "yy": value_yy,
        "yz": value_yz,

        "zx": value_zx,
        "zy": value_zy,
        "zz": value_zz,
    }

if __name__ == "__main__":
    # 模型参数
    J = 1.0
    gamma = 0.6
    Gamma = 0.6
    alpha = -0.5
    h = 0.4

    N = 20

    y = []
    for r in range(1, N - 1):
        terms = sig_ab_r(N, J, gamma, Gamma, alpha, h,r)
        y.append(terms["xx"])

    plt.plot(y, label="x")
    plt.show()