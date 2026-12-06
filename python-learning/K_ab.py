r"""扫描周期 XY–Gamma 链在磁场 h 下的三个加权 QFI 矩阵。

运行：python xy_gamma_kab.py
可选：python xy_gamma_kab.py --h-min 0 --h-max 2 --h-points 801
依赖：NumPy、SciPy、Matplotlib

默认取 N=100、alpha=-0.5，并在偶宇称扇区计算。
三张图显示 q=0、q=π、q=q_*(h) 时的完整 K_ab。
对每个 h，重新在 [0,π] 上最大化 K 的最大特征值。
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.optimize import minimize_scalar


DEFAULT_OUTPUT = Path(r"D:\python-code\python-working\python-learning\K_ab")
AXES = "xyz"


def momentum_contractions(N, J, gamma, Gamma, alpha, h):
    """半整数动量网格上的 f_k、n_k、p_k，必要时修正偶宇称。"""
    k = (2 * np.pi / N) * (np.arange(N) - (N - 1) / 2)
    a = J * gamma
    g = Gamma * (1 + alpha)
    d = Gamma * (1 - alpha)
    sine = np.sin(k)
    xi = J * np.cos(k) - h
    delta = (-g + 1j * a) * sine
    energy = np.hypot(xi, np.abs(delta))
    epsilon = 2 * (energy + d * sine)
    f_k = (epsilon < 0).astype(int)
    raw_count = int(f_k.sum())
    if raw_count % 2:
        # 翻转最接近零能的模式，得到此扇区的最低能偶宇称态。
        index = int(np.argmin(np.abs(epsilon)))
        f_k[index] = 1 - f_k[index]

    R_k = 1 - f_k - f_k[::-1]
    D_k = f_k - f_k[::-1]
    xi_ratio = np.divide(xi, energy, out=np.ones_like(xi), where=energy > 0)
    delta_ratio = np.divide(delta, energy, out=np.zeros_like(delta), where=energy > 0)
    n_k = (1 + D_k - R_k * xi_ratio) / 2
    p_k = R_k * delta_ratio / 2
    return k, f_k, n_k, p_k, raw_count


def real_space_contractions(k, n_k, p_k):
    """保留 Fourier 网格的起点相位，计算 0≤r≤N/2 的 G_r、P_r。"""
    r = np.arange(k.size // 2 + 1)
    phase = np.exp(1j * k[0] * r)
    G = phase * np.fft.ifft(n_k)[:r.size]
    P = phase.conj() * np.fft.fft(p_k)[:r.size] / k.size
    return G, P


def pfaffian(matrix):
    """使用带主元选择的反对称消元计算单个实 Pfaffian。"""
    work = matrix.copy()
    value = 1.0
    for i in range(0, len(work), 2):
        j = i + 1 + int(np.argmax(np.abs(work[i, i + 1:])))
        if work[i, j] == 0:
            return 0.0
        if j != i + 1:
            work[[i + 1, j], :] = work[[j, i + 1], :]
            work[:, [i + 1, j]] = work[:, [j, i + 1]]
            value = -value
        pivot = work[i, i + 1]
        value *= pivot
        x, y = work[i, i + 2:], work[i + 1, i + 2:]
        work[i + 2:, i + 2:] += (np.outer(y, x) - np.outer(x, y)) / pivot
    return value


def prefix_pfaffians(wick):
    """复用消元，计算每个偶数阶前缀主子矩阵的 Pfaffian。"""
    work = wick.copy()
    values = np.zeros(len(work) // 2)
    prefix = 1.0
    start = 0
    while start < len(work):
        stop = start + 2
        pivot = work[start, start + 1]
        values[stop // 2 - 1] = prefix * pivot
        if abs(pivot) < 1e-7:
            # 小主元时扩大当前消元块，保留每个中间距离的 Pfaffian。
            while stop < len(work) and abs(pivot) < 1e-7:
                stop += 2
                pivot = pfaffian(work[start:stop, start:stop])
                values[stop // 2 - 1] = prefix * pivot
            if stop < len(work):
                cross = work[start:stop, stop:]
                work[stop:, stop:] += cross.T @ np.linalg.solve(
                    work[start:stop, start:stop], cross
                )
        elif stop < len(work):
            x, y = work[start, stop:], work[start + 1, stop:]
            work[stop:, stop:] += (np.outer(y, x) - np.outer(x, y)) / pivot
        prefix *= pivot
        start = stop
    return values


def transverse_string(blocks, rotation, distance, species):
    """在给定横向轴上构造全部 r≤N/2 的 Wick–Pfaffian 字符串。"""
    rotated = rotation @ blocks @ rotation.T
    entries = rotated[distance, species[:, None], species[None, :]]
    upper = np.triu(entries, 1)
    wick = upper - upper.T
    signs = (-1.0) ** np.arange(1, len(blocks))
    try:
        values = signs * prefix_pfaffians(wick)
    except np.linalg.LinAlgError:
        values = np.full(len(signs), np.nan)
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 1 + 1e-8:
        # 近奇异时用原始带主元的逐距离算法复核。
        values = signs * np.array(
            [pfaffian(wick[:size, :size]) for size in range(2, len(wick) + 1, 2)]
        )
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 1 + 1e-7:
        raise ArithmeticError("横向自旋关联超出物理范围。")
    return values


def spin_correlations(G, P, angle):
    """返回所有环距离上的三个主轴连接关联和主轴变换 O。"""
    # 将四种 Wick 收缩写为按 (A, iB) 排列的实反对称 Majorana 块。
    blocks = np.empty((G.size, 2, 2))
    blocks[:, 0, 0] = -2 * (G.imag + P.imag)
    blocks[:, 1, 1] = -2 * (G.imag - P.imag)
    blocks[:, 0, 1] = 2 * (G.real + P.real)
    blocks[:, 1, 0] = 2 * (P.real - G.real)
    blocks[0, 0, 1] -= 1
    blocks[0, 1, 0] += 1

    c, s = np.cos(angle), np.sin(angle)
    O = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    # 对称横向关联在交换主轴基中对角化，宇称使 xz、yz 为零。
    N = 2 * (G.size - 1)
    sites, species = divmod(np.arange(1, N + 1), 2)
    distance = np.maximum(sites[None, :] - sites[:, None], 0)
    half = np.empty((G.size, 3))
    half[0] = [1, 1, 1 - (1 - 2 * G[0].real)**2]
    half[1:, 0] = transverse_string(blocks, O[:2, :2], distance, species)
    half[1:, 1] = transverse_string(blocks, np.array([[-s, c], [-c, -s]]),
                                    distance, species)
    half[1:, 2] = 4 * (np.abs(P[1:])**2 - np.abs(G[1:])**2)
    r = np.arange(N)
    # 平移不变的对称关联满足 C_sym(N-r) = C_sym(r)。
    return half[np.minimum(r, N - r)], O


def to_lab_axes(components, O):
    """把主轴对角分量变回题目定义的 x、y、z 矩阵。"""
    return np.einsum("ia,...i,ib->...ab", O, components, O)


def separation_weights(N, q):
    """计算 T_r(q)，其中 r=0,…,N-1 且 j 从 1 开始。"""
    r = np.arange(N)
    count = N - r
    if q == 0:
        return count.astype(float)
    if q == np.pi:
        return count * (-1.0)**r
    # 对 q→0、π 用 sinc 比值，避免直接除以很小的 sin(q)。
    angle = min(q, np.pi - q)
    ratio = count * np.sinc(count * angle / np.pi) / np.sinc(angle / np.pi)
    if q > np.pi / 2:
        ratio *= (-1.0)**(count - 1)
    return (count * np.cos(q * r) + ratio * np.cos((N + 1) * q)) / 2


def qfi_matrix(correlations, O, q):
    """对全部环距离求和并转回实验室 x、y、z 轴。"""
    weights = separation_weights(len(correlations), q)
    weights[1:] *= 2
    return to_lab_axes(weights @ correlations, O)


def cosine_coefficients(correlations):
    """把完整 K(q) 的主轴分量写成关于 q 的余弦多项式。

    cos(qi)cos(qj)=[cos(q(i-j))+cos(q(i+j))]/2。
    第一部分按 |i-j| 收集，第二部分按 i+j 收集。
    """
    N = len(correlations)
    coef = np.zeros((2 * N + 1, correlations.shape[1]))
    coef[:N] = (N - np.arange(N))[:, None] * correlations
    coef[0] *= 0.5
    prefix_by_parity = np.empty_like(correlations)
    prefix_by_parity[0::2] = np.cumsum(correlations[0::2], axis=0) - correlations[0] / 2
    prefix_by_parity[1::2] = np.cumsum(correlations[1::2], axis=0)
    site_sum = np.arange(2, 2 * N + 1)
    last_distance = np.minimum(site_sum - 2, 2 * N - site_sum)
    coef[site_sum] += prefix_by_parity[last_distance]
    return coef


def maximize_over_q(correlations):
    """在 [0,π] 优化，用二阶导上界控制未采样的峰高。"""
    coef = cosine_coefficients(correlations)
    harmonic = np.arange(len(coef))
    segments = 32 * len(correlations)
    q_grid = np.linspace(0, np.pi, segments + 1)
    padded = np.zeros((segments + 1, coef.shape[1]))
    padded[:len(coef)] = coef / 2
    padded[0] *= 2
    values = dct(padded, type=1, axis=0)
    row, axis = np.unravel_index(values.argmax(), values.shape)
    best, q_best = float(values[row, axis]), float(q_grid[row])
    tolerance = 5e-9 * max(1.0, best)
    curvature = (harmonic**2) @ np.abs(coef)

    def evaluate(q, component):
        return float(np.cos(harmonic * q) @ coef[:, component])

    # 线性插值的误差上界为 M(Δq)^2/8，其中 M≥max|d²K/dq²|。
    upper = np.maximum(values[:-1], values[1:]) + curvature * (np.pi / segments)**2 / 8
    rows, channels = np.where(upper > best + tolerance)
    pending = [(q_grid[i], q_grid[i + 1], values[i, j], values[i + 1, j], j)
               for i, j in zip(rows, channels)]
    for left, right, _, _, j in pending:
        fit = minimize_scalar(lambda q: -evaluate(q, j), bounds=(left, right),
                              method="bounded", options={"xatol": 1e-12})
        if -fit.fun > best + 1e-12:
            best, q_best = -fit.fun, float(fit.x)
    while pending:
        left, right, f_left, f_right, j = pending.pop()
        if max(f_left, f_right) + curvature[j] * (right - left)**2 / 8 <= best + tolerance:
            continue
        middle = (left + right) / 2
        f_mid = evaluate(middle, j)
        if f_mid > best + 1e-12:
            best, q_best = f_mid, float(middle)
        pending.extend(((left, middle, f_left, f_mid, j), (middle, right, f_mid, f_right, j)))
    return q_best, best


def scan_field(fields, N, J, gamma, Gamma, alpha):
    """每个 h 只计算一次自旋关联，并求三套矩阵。"""
    momenta = np.empty((3, len(fields)))
    momenta[0] = 0.0
    momenta[1] = np.pi
    matrices = np.empty((3, len(fields), 3, 3))
    angle = np.arctan2(Gamma * (1 + alpha), J * gamma) / 2
    for i, h in enumerate(fields):
        k, _, n_k, p_k, _ = momentum_contractions(N, J, gamma, Gamma, alpha, h)
        G, P = real_space_contractions(k, n_k, p_k)
        correlations, O = spin_correlations(G, P, angle)
        q_star, optimum = maximize_over_q(correlations)
        momenta[2, i] = q_star
        for j, q in enumerate(momenta[:, i]):
            matrices[j, i] = qfi_matrix(correlations, O, q)

        # q=0 的纵向结果可由总粒子数方差独立核对。
        uniform = 4 * np.sum(n_k * (1 - n_k) + np.abs(p_k)**2)
        if not np.isclose(matrices[0, i, 2, 2], uniform, rtol=1e-8, atol=1e-8):
            raise ArithmeticError(f"h={h:g} 时 K_zz(0) 与总粒子数方差不一致。")
        if not np.isclose(np.linalg.eigvalsh(matrices[2, i])[-1],
                          optimum, rtol=1e-8, atol=1e-8):
            raise ArithmeticError(f"h={h:g} 时 q_* 的两种计算结果不一致。")
    return momenta, matrices


def plot_nine_grid(plt, ticker, fields, matrices, caption, state, output, stem):
    """三行三列按 x、y、z 排列，每格画一个完整分量随 h 的变化。"""
    figure, axes = plt.subplots(3, 3, sharex=True, figsize=(7.2, 5.35),
                                layout="constrained")
    for (a, b), ax in np.ndenumerate(axes):
        series = matrices[:, a, b]
        ax.axhline(0, color="#cbd3da", linewidth=0.65, zorder=0)
        ax.plot(fields, series, color="#245c7a", linewidth=0.9)
        ax.set_title(rf"$K_{{{AXES[a]}{AXES[b]}}}$", loc="left", pad=4)
        ax.set_xlim(fields[0], fields[-1])
        if np.all(series == 0):
            ax.set_ylim(-0.05, 0.05)
            ax.set_yticks([0])
        else:
            ax.margins(y=0.1)
            ax.yaxis.set_major_locator(ticker(nbins=4))
    axes[-1, 0].xaxis.set_major_locator(ticker(nbins=5))
    figure.suptitle(caption + "\n" + state, fontsize=10)
    figure.supxlabel(r"Magnetic field $h$")
    figure.supylabel(r"QFI matrix element $K_{ab}$")
    for extension in ("pdf", "png"):
        figure.savefig(output / f"{stem}.{extension}", dpi=400, facecolor="white")
    plt.close(figure)


def write_table(output, fields, momenta, matrices):
    columns = [f"K_{a}{b}" for a in AXES for b in AXES]
    with (output / "kab_vs_h.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "h", "q", "q_over_pi", "QFI_z", "lambda_max", *columns])
        for label, q_series, K_series in zip(("q0", "qpi", "qstar"), momenta, matrices):
            eigenvalues = np.linalg.eigvalsh(K_series)[:, -1]
            writer.writerows(
                [label, h, q, q / np.pi, K[2, 2], eigenvalue, *K.ravel()]
                for h, q, K, eigenvalue in zip(fields, q_series, K_series, eigenvalues)
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=100, help="偶数链长")
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=-0.5)
    parser.add_argument("--h-min", type=float, default=0.0, help="磁场扫描起点")
    parser.add_argument("--h-max", type=float, default=2.0, help="磁场扫描终点")
    parser.add_argument("--h-points", type=int, default=801, help="磁场采样点数")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT, help="图和 CSV 的输出目录")
    args = parser.parse_args()
    if args.N < 2 or args.N % 2:
        parser.error("--N 必须为至少为 2 的偶数。")
    if not np.isfinite([args.J, args.gamma, args.Gamma, args.alpha, args.h_min, args.h_max]).all():
        parser.error("模型参数必须为有限实数。")
    if args.h_min >= args.h_max or args.h_points < 2:
        parser.error("磁场扫描要求 --h-min 小于 --h-max，且至少采样两个点。")
    fields = np.linspace(args.h_min, args.h_max, args.h_points)
    print(f"N={args.N}，alpha={args.alpha:g}，扫描 {len(fields)} 个磁场点。", flush=True)
    momenta, matrices = scan_field(fields, args.N, args.J, args.gamma, args.Gamma, args.alpha)

    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.out_dir, fields, momenta, matrices)
    state = (fr"$N={args.N},\ J={args.J:g},\ \gamma={args.gamma:g},\ "
             fr"\Gamma={args.Gamma:g},\ \alpha={args.alpha:g}$")
    figures = (
        ("01_kab_q0", r"$q=0$"),
        ("02_kab_qpi", r"$q=\pi$"),
        ("03_kab_qstar", r"$q=q_\ast(h)$ (maximizes $\lambda_{\max}[K(q;h)]$)"),
    )
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "path.simplify": False,
    }
    with mpl.rc_context(style):
        for (stem, caption), series in zip(figures, matrices):
            plot_nine_grid(plt, MaxNLocator, fields, series, caption, state, args.out_dir, stem)
    print(f"图片与 CSV 已保存至 {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
