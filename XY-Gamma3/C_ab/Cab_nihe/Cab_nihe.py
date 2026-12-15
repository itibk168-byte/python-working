"""计算并拟合三组 C_ab(r)，输出三张九宫格和拟合常数 CSV。

参数组顺序为无能隙相、反铁磁相、顺磁相。所有分量统一使用
r=1 到 r=50 的 50 个格点距离。r=0 只用于展示原始值。
幂律中的 d(r) = N/pi * sin(pi*r/N)。
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import least_squares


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



def compute_cab(J, gamma, Gamma, h, alpha, N):
    """用一组标量 h、alpha 计算九个关联函数。"""
    pair, _, _, k, _, f_k, _ = f(J, gamma, Gamma, alpha, h, N)

    a_k = J * np.cos(k) - h
    b_k = (-Gamma * (alpha + 1) + 1j * J * gamma) * np.sin(k)
    R_k = np.sqrt(a_k ** 2 + np.abs(b_k) ** 2)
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


COMPONENTS = tuple(a + b for a in "xyz" for b in "xyz")
PHASES = {
    "gapless": ("无能隙相", "Gapless"),
    "afm": ("反铁磁相", "Antiferromagnetic"),
    "pm": ("顺磁相", "Paramagnetic"),
}
FIT_R_MIN = 1
FIT_R_MAX = 50
MIN_RELATIVE_SCALE = 1e-10


@dataclass
class FitResult:
    model: str
    r: np.ndarray
    predicted: np.ndarray
    constants: dict[str, float]
    expression: str


def fit_oscillatory_power(r, values, N, include_offset):
    """拟合 [A cos(qr) + B sin(qr) + D]/d(r)^p，平面分量固定 D=0。"""
    d = (N / np.pi) * np.sin(np.pi * r / N)
    p_start = 2.0 if include_offset else 0.5
    weights = (d / d[0]) ** p_start
    target = values * weights

    def solve_linear(q, p):
        basis = [np.cos(q * r), np.sin(q * r)]
        if include_offset:
            basis.append(np.ones_like(r))
        design = np.column_stack(basis) / d[:, None] ** p
        weighted_design = design * weights[:, None]
        coeffs = np.linalg.lstsq(weighted_design, target, rcond=None)[0]
        return coeffs, design @ coeffs

    def residual(params):
        _, predicted = solve_linear(*params)
        return (predicted - values) * weights

    # 先扫描波数。给定 q 和 p 时，振幅和偏置都可用线性最小二乘求出。
    q_grid = np.linspace(0.01, np.pi - 0.01, 513)
    q_start = min(q_grid, key=lambda q: np.linalg.norm(residual((q, p_start))))
    solution = least_squares(
        residual, (q_start, p_start), bounds=((0, 0), (np.pi, 5)),
        ftol=1e-12, xtol=1e-12, gtol=1e-12,
    )
    if not solution.success:
        raise ValueError("振荡幂律拟合未收敛。")
    q, p = solution.x
    coeffs, predicted = solve_linear(q, p)
    A, B = coeffs[:2]
    constants = {"A": A, "B": B, "p": p, "q": q}
    numerator = f"{A:.9g}*cos({q:.9g}*r) {B:+.9g}*sin({q:.9g}*r)"
    if include_offset:
        D = coeffs[2]
        constants["D"] = D
        numerator += f" {D:+.9g}"
    return FitResult(
        "oscillatory_power", r, predicted, constants,
        f"({numerator}) / d(r)^{p:.9g}",
    )


def fit_staggered_plateau(r, values):
    stagger = (-1.0) ** r
    A = float(np.mean(values * stagger))
    return FitResult(
        "staggered_plateau", r, A * stagger, {"A": A}, f"{A:.9g}*(-1)^r",
    )


def fit_exponential_power(r, values, staggered, short_distance_correction):
    """保留符号并按相对幅度加权，需要描述变号时使用 A+B/r 前因子。"""
    stagger = (-1.0) ** r if staggered else np.ones_like(r, dtype=float)
    distance = r.astype(float)
    scale = np.max(np.abs(values))
    target = values / scale
    # 给误差分母设下限，避免接近零的数值误差获得无限权重。
    weights = 1 / np.maximum(np.abs(target), MIN_RELATIVE_SCALE)

    def solve_linear(p, decay_rate):
        envelope = stagger * distance ** (-p) * np.exp(-decay_rate * distance)
        design = (np.column_stack((envelope, envelope / distance))
                  if short_distance_correction else envelope[:, None])
        coefficients = np.linalg.lstsq(
            design * weights[:, None], target * weights, rcond=None,
        )[0]
        return coefficients, design @ coefficients

    def residual(parameters):
        return (solve_linear(*parameters)[1] - target) * weights

    start = (0.5, 0.3) if staggered else (2.0, 1.0)
    solution = least_squares(
        residual, start, bounds=((0, 1e-8), (np.inf, np.inf)),
        ftol=1e-12, xtol=1e-12, gtol=1e-12,
    )
    if not solution.success:
        raise ValueError("指数衰减拟合未收敛。")
    p, decay_rate = solution.x
    coefficients, predicted = solve_linear(p, decay_rate)
    A = coefficients[0] * scale
    xi = 1 / decay_rate
    factor = "*(-1)^r" if staggered else ""
    model = "staggered_exponential_power" if staggered else "exponential_power"
    constants = {"A": A, "p": p, "xi": xi}
    prefactor = f"{A:.9g}"
    if short_distance_correction:
        B = coefficients[1] * scale
        constants["B"] = B
        prefactor = f"({A:.9g} {B:+.9g}/r)"
        model += "_with_correction"
    return FitResult(
        model, r, predicted * scale, constants,
        f"{prefactor}{factor} * r^({-p:.9g}) * exp(-r/{xi:.9g})",
    )


def fit_cab(Cab, phase, N):
    r = np.arange(FIT_R_MIN, FIT_R_MAX + 1)
    fits = {}
    for component, values in zip(COMPONENTS, Cab):
        if component == "yx" and np.array_equal(values, Cab[COMPONENTS.index("xy")]):
            fits[component] = fits["xy"]
            continue
        observed = values[r]
        if not np.any(observed):
            fits[component] = FitResult("zero", r, np.zeros_like(observed), {}, "0")
            continue

        planar = "z" not in component
        try:
            if phase == "gapless":
                fit = fit_oscillatory_power(r, observed, N, include_offset=not planar)
            elif phase == "afm" and planar:
                fit = fit_staggered_plateau(r, observed)
            else:
                fit = fit_exponential_power(
                    r, observed, staggered=planar,
                    short_distance_correction=phase == "pm" and component == "yy",
                )
        except ValueError as error:
            raise ValueError(f"{PHASES[phase][0]} C_{component}: {error}") from error
        fits[component] = fit
    return fits


def plot_cab(Cab, fits, phase, h, alpha, N):
    """保留带符号的原始数据，并只在各模型的拟合窗口内画拟合线。"""
    r = np.arange(FIT_R_MAX + 1)
    fig, axes = plt.subplots(
        3, 3, figsize=(16, 9), sharex=True, layout="constrained",
    )
    fig.suptitle(
        rf"{PHASES[phase][1]}   $h={h},\ \alpha={alpha},\ N={N}$",
        fontsize=16,
    )
    data_style = dict(color="#176B86", linewidth=1.5, marker=".", markersize=5)
    fit_style = dict(color="#B6431F", linewidth=1.9, linestyle="--")
    for ax, component, values in zip(axes.flat, COMPONENTS, Cab):
        fit = fits[component]
        ax.plot(r, values[r], **data_style)
        if fit.model != "zero":
            ax.plot(fit.r, fit.predicted, **fit_style)
        else:
            ax.set_yticks([0])
        if fit.model.startswith(("exponential", "staggered_exponential")) or (
            phase == "gapless" and component == "zz"
        ):
            bottom = 0.2 if phase == "gapless" else 0.42
            inset = ax.inset_axes([0.50, bottom, 0.42, 0.48])
            inset.semilogy(fit.r, np.abs(values[fit.r]), **data_style)
            inset.semilogy(fit.r, np.abs(fit.predicted), **fit_style)
            inset.set_title(r"$|C_{ab}|$ in fit window", fontsize=8)
            inset.yaxis.tick_right()
            inset.tick_params(labelsize=7, length=2)
        ax.set_title(rf"$C_{{{component}}}(r)$")
        ax.margins(y=0.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)

    for ax in axes[-1]:
        ax.set_xlabel(r"$r$ (lattice sites)")
    fig.legend(
        [Line2D([], [], **data_style), Line2D([], [], **fit_style)],
        ["Numerical data", f"Fit: r={FIT_R_MIN}–{FIT_R_MAX}"],
        loc="upper right", ncols=2, frameon=False,
    )
    return fig


def result_rows(index, phase, h, alpha, N, J, gamma, Gamma, Cab, fits):
    for component, values in zip(COMPONENTS, Cab):
        fit = fits[component]
        observed = values[fit.r]
        errors = fit.predicted - observed
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        rms_data = float(np.sqrt(np.mean(observed ** 2)))
        yield {
            "point": index, "phase": PHASES[phase][0], "h": h, "alpha": alpha,
            "N": N, "J": J, "gamma": gamma, "Gamma": Gamma,
            "component": component, "r_min": fit.r[0], "r_max": fit.r[-1],
            "n_points": len(fit.r),
            "model": fit.model, **fit.constants,
            "RMSE": rmse, "relative_RMSE": rmse / rms_data if rms_data else "",
            "expression": fit.expression,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument(
        "--h", type=float, nargs=3, default=(0.4, 0.4, 1.4),
        metavar=("H1", "H2", "H3"), help="依次为无能隙相、反铁磁相、顺磁相的 h",
    )
    parser.add_argument(
        "--alpha", type=float, nargs=3, default=(-0.5, 0.5, 0.5),
        metavar=("A1", "A2", "A3"), help="与 h 按同样顺序配对",
    )
    parser.add_argument("--N", type=int, default=100)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(r"D:\python-code\python-working\XY-Gamma3\C_ab\Cab_nihe"),
        help="图像及拟合结果目录（默认：%(default)s）",
    )
    parser.add_argument("--no-show", action="store_true", help="保存后跳过弹窗")
    args = parser.parse_args()

    if args.N < 2 * FIT_R_MAX or args.N % 2:
        parser.error(f"--N 必须是大于等于 {2 * FIT_R_MAX} 的偶数，拟合距离需满足 r <= N/2。")
    points = list(zip(args.h, args.alpha))
    if not np.isfinite(points).all():
        parser.error("--h 和 --alpha 的分量必须是有限实数。")
    if len(set(points)) != len(points):
        parser.error("三个 (h, alpha) 参数点必须不同。")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (phase, (h, alpha)) in enumerate(zip(PHASES, points), start=1):
        Cab = compute_cab(args.J, args.gamma, args.Gamma, h, alpha, args.N)
        fits = fit_cab(Cab, phase, args.N)
        rows.extend(result_rows(
            index, phase, h, alpha, args.N, args.J, args.gamma, args.Gamma, Cab, fits,
        ))
        fig = plot_cab(Cab, fits, phase, h, alpha, args.N)
        path = output_dir / f"Cab_fit_point_{index}_{phase}.png"
        fig.savefig(path, dpi=200)
        print(f"{PHASES[phase][0]} (h={h}, alpha={alpha}) → {path}")
        for component, fit in fits.items():
            print(f"  C_{component}(r) = {fit.expression}")
        if args.no_show:
            plt.close(fig)

    csv_path = output_dir / "Cab_fit_results.csv"
    fields = [
        "point", "phase", "h", "alpha", "N", "J", "gamma", "Gamma",
        "component", "r_min", "r_max", "n_points", "model", "A", "B", "D", "p", "q", "xi",
        "RMSE", "relative_RMSE", "expression",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"拟合常数和残差 → {csv_path}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
