import numpy as np

# 参数设置


# 能谱
def ep_num(J,Gamma,gamma,alpha,h):
    count = 0
    for k in np.linspace(-np.pi,np.pi,100):
        epsilon = 2 * Gamma * (1 - alpha) * np.sin(k)
        + 2 * np.sqrt((J * np.cos(k) - h) ** 2 + ((J * gamma) ** 2 + (Gamma * (alpha + 1)) ** 2) ** 2 * np.sin(k) ** 2)
        if epsilon <= 0:
            count += 1
    return count


# 计算n_k,p_k
def n_k(J, Gamma, gamma, alpha, h, N):
    if N <= 0 or N % 2 != 0:
        raise ValueError("N 必须是正偶数")

    m = np.arange(-(N // 2), N // 2)
    k = (2 * m + 1) * np.pi / N

    a = J * gamma
    g = Gamma * (1 + alpha)
    d = Gamma * (1 - alpha)

    xi = J * np.cos(k) - h
    delta = (-g + 1j * a) * np.sin(k)
    E = np.sqrt(xi**2 + np.abs(delta)**2)
    if np.any(E == 0):
        raise ValueError("存在 E_k = 0 的成对模式，需要指定简并块的基底")

    epsilon = 2 * (E + d * np.sin(k))
    f = (epsilon < 0).astype(int)

    # 若负能模的占据数为奇数，翻转代价最小的模式以满足偶宇称。
    if f.sum() % 2:
        idx = np.argmin(np.abs(epsilon))
        f[idx] = 1 - f[idx]

    # k 按从小到大排列，反转数组即可把每个 k 配到 -k。
    f_minus = f[::-1]
    R = 1 - f - f_minus
    D = f - f_minus

    n = 0.5 * (1 + D - R * xi / E)
    p = R * delta / (2 * E)
    return k, n, p


# 计算二点majorana收缩函数
def two_majorana(J, gamma, alpha, h, N, r):
    k, n, p = n_k(J, gamma, gamma, alpha, h, N)
    phase = np.exp(1j * k * r)

# 计算G_r,P_r
    G = np.mean(phase * n)  # G_r
    G_minus = G.conjugate()  # G_{-r}，因为 n_k 是实数
    P = np.mean(phase.conjugate() * p)  # P_r，使用 e^{-ikr}
    P_star = P.conjugate()  # P_r^*
    delta = int(r == 0)  # Kronecker δ_{r,0}

    AA = delta + G - G_minus + P - P_star
    AB = delta - G - G_minus - P - P_star
    BA = -delta + G + G_minus - P - P_star
    BB = -delta - G + G_minus + P - P_star

    return AA, AB, BA, BB

# 构造Pfaffian矩阵
def pfaffian_matrix(J, gamma, alpha, h, N, operators):
    size = len(operators)
    matrix = np.zeros((size, size), dtype=complex)

    for i in range(size):
        for j in range(size):
            r = j - i
            AA, AB, BA, BB = two_majorana(J, gamma, alpha, h, N, r)
            if i < j:
                matrix[i][j] =










