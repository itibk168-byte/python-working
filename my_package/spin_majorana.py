from functools import reduce
from operator import matmul
import numpy as np

def spin_pair_terms(i, j):
    """返回九项 sigma_i^a sigma_j^b 的 A、B 展开。"""
    if not 1 <= i < j:
        raise ValueError("需要满足 1 <= i < j")

    Ai, Bi = (i, "A"), (i, "B")
    Aj, Bj = (j, "A"), (j, "B")

    L = [(l, name) for l in range(1, i) for name in ("A", "B")]
    S = [(l, name) for l in range(i + 1, j) for name in ("A", "B")]
    T = L + S  # j 左边的所有 A_l B_l，跳过 l = i

    return {
        "xx": (1,  [Bi] + S + [Aj]),
        "xy": (1j, [Bi] + S + [Bj]),
        "xz": (1,  L + [Ai, Aj, Bj]),

        "yx": (1j, [Ai] + S + [Aj]),
        "yy": (-1, [Ai] + S + [Bj]),
        "yz": (1j, L + [Bi, Aj, Bj]),

        "zx": (1,  T + [Aj]),
        "zy": (1j, T + [Bj]),
        "zz": (1,  [Ai, Bi, Aj, Bj]),
    }


def spin_pair_matrices(AB, i, j):
    """使用 ab_matrices(N) 得到的 AB 字典，计算九项算符矩阵。"""
    return {
        key: factor * reduce(matmul, (AB[op] for op in ops))
        for key, (factor, ops) in spin_pair_terms(i, j).items()
    }

def ab_matrices(N):
    """返回以 (格点, 'A' 或 'B') 为键的算符矩阵字典。"""
    if N < 1:
        raise ValueError("N 必须至少为 1")

    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.diag([1, -1]).astype(complex)

    AB = {}
    for j in range(1, N + 1):
        left = [Z] * (j - 1)
        right = [I] * (N - j)
        AB[j, "A"] = reduce(np.kron, left + [X] + right)
        AB[j, "B"] = reduce(np.kron, left + [-1j * Y] + right)

    return AB