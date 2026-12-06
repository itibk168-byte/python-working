import scipy.sparse as sp
import my_package.spin_multibody as spin
from scipy.sparse.linalg import eigsh
import matplotlib.pyplot as plt
import numpy as np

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

def two_spin_correlation(N, J, gamma, Gamma, alpha, h, i, j, A, B):
    operator = spin.two_site_kron(A,i,B,j,N)
    e0,psi = Hamiltonian(N, J, gamma, Gamma, alpha, h)
    value = psi.conj() @ operator @ psi
    return value

def one_spin_correlation(N, J, gamma, Gamma, alpha, h, i, A):
    operator = spin.one_site_kron(A,i,N)
    e0,psi = Hamiltonian(N, J, gamma, Gamma, alpha, h)
    value = psi.conj() @ operator @ psi
    return value

def C_ab(N, J, gamma, Gamma, alpha, h, i, j, A, B):
    value = (1 / 2 * (two_spin_correlation(N, J, gamma, Gamma, alpha, h, i, j, A, B) + two_spin_correlation(N, J, gamma, Gamma, alpha, h, i, j, B, A))
             - one_spin_correlation(N, J, gamma, Gamma, alpha, h, i, A) * one_spin_correlation(N, J, gamma, Gamma, alpha, h, j, B))
    return value

def K_ab(N, J, gamma, Gamma, alpha, h, A, B, q):
    value = 0
    for i in range(1,N + 1):
        for j in range(1,N + 1):
            value += np.cos(q * i) * np.cos(q * j) * C_ab(N, J, gamma, Gamma, alpha, h, i, j, A, B)
    return value


if __name__ == "__main__":
    # 模型参数
    J = 1.0
    gamma = 0.6
    Gamma = 0.6
    alpha = -0.5
    h = 0.4

    N = 16

    # y = []
    # for r in range(1, N - 1):
    #     value = C_ab(N, J, gamma, Gamma, alpha, h, 1, 1+r, X, X)
    #     y.append(value.real)
    #
    # plt.plot(range(1, N - 1), y)
    # plt.show()
    value = 0
    for q in np.linspace(0, np.pi, 100):
        lambda_1 = (K_ab(N, J, gamma, Gamma, alpha, h, X, X, q) + K_ab(N, J, gamma, Gamma, alpha, h, Y, Y, q)
                    + np.sqrt((K_ab(N, J, gamma, Gamma, alpha, h, X, X, q) - K_ab(N, J, gamma, Gamma, alpha, h, Y, Y, q)) ** 2 + 4 * K_ab(N, J, gamma, Gamma, alpha, h, X, Y, q))) / 2
        lambda_2 = (K_ab(N, J, gamma, Gamma, alpha, h, X, X, q) + K_ab(N, J, gamma, Gamma, alpha, h, Y, Y, q)
                    - np.sqrt((K_ab(N, J, gamma, Gamma, alpha, h, X, X, q) - K_ab(N, J, gamma, Gamma, alpha, h, Y, Y, q)) ** 2 + 4 * K_ab(N, J, gamma, Gamma, alpha, h, X, Y, q))) / 2
        lambda_3 = K_ab(N, J, gamma, Gamma, alpha, h, Z, Z, q)
        max_lambda = max(lambda_1, lambda_2, lambda_3)
        if max_lambda > value:
            value = max_lambda

    print(value)

