r"""XY–Gamma 周期链的最优余弦加权 QFI。

运行：python QFI_phase.py
依赖：NumPy、SciPy、Matplotlib
重画：python QFI_phase.py --plot-only
图片默认写入 D:\python-code\python-working\python-learning\QFI。
数据默认保存在脚本旁的 results 目录。--output 可为两者指定同一目录。

以原始余弦权重在连续 q∈[0,π] 和单位自旋方向上优化总 QFI。
基态取两个物理宇称扇区中能量最低的纯态，能量数值简并时选偶宇称。
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib as mpl
import matplotlib.patheffects as path_effects
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator
from scipy.fft import dct
from scipy.optimize import minimize_scalar


J, GAMMA_XY, GAMMA = 1.0, 0.6, 0.6
ALPHA_FIXED, H_FIXED = -0.5, 0.4
ALPHA_EXTRA, H_EXTRA = 0.5, 1.2
FIGURE_OUTPUT = Path(r"D:\python-code\python-working\python-learning\QFI")
SIZES = tuple(range(32, 513, 2))
SAMPLES = (
    ("A1", "AF", 0.50, 0.35), ("A2", "AF", 0.00, 0.65),
    ("A3", "AF", -0.15, 0.80), ("C1", "Chiral", -0.50, 0.40),
    ("C2", "Chiral", -0.75, 0.82), ("C3", "Chiral", -0.95, 1.24),
    ("P1", "PM", -0.70, 1.65), ("P2", "PM", 0.00, 1.32),
    ("P3", "PM", 0.50, 1.80),
)
FIELDS = ("F_opt", "q_star_over_pi", "n_x", "n_y", "n_z",
          "parity", "energy", "sector_gap")


def pfaffian(matrix):
    """带部分主元选择的反对称消元。"""
    work = matrix.copy()
    result = 1.0
    for i in range(0, len(work), 2):
        j = i + 1 + np.argmax(np.abs(work[i, i + 1:]))
        if work[i, j] == 0:
            return 0.0
        if j != i + 1:
            work[[i + 1, j], :] = work[[j, i + 1], :]
            work[:, [i + 1, j]] = work[:, [j, i + 1]]
            result = -result
        pivot = work[i, i + 1]
        result *= pivot
        x, y = work[i, i + 2:], work[i + 1, i + 2:]
        work[i + 2:, i + 2:] += (np.outer(y, x) - np.outer(x, y)) / pivot
    return result


def prefix_pfaffians(work):
    """共享 Wick 消元，返回全部偶阶首要子矩阵的 Pfaffian。"""
    work = work.copy()
    values = np.empty(len(work) // 2)
    prefix = 1.0
    start = 0
    while start < len(work):
        stop = start + 2
        pivot = work[start, start + 1]
        values[stop // 2 - 1] = prefix * pivot
        if abs(pivot) < 1e-7:
            # 若当前首要子块近奇异，扩大消元块。仍直接记录每个短距离的值。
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


class XYGammaQFI:
    """由两个宇称扇区的 JW 收缩得到有限环的 QFI。"""

    def __init__(self, N, q_samples_per_site=32):
        self.N = N
        self.harmonics = np.arange(2 * N + 1)
        self.grid_intervals = q_samples_per_site * N
        half_radius = np.arange(N // 2 + 1)
        self.fold = np.minimum(np.arange(N), N - np.arange(N))
        indices = np.arange(1, N + 1)
        sites, self.species = divmod(indices, 2)
        self.distances = sites[None, :] - sites[:, None]
        self.stagger = (-1.0) ** half_radius[1:]
        self.sums = np.arange(2, 2 * N + 1)
        self.sum_cutoff = np.minimum(self.sums - 2, 2 * N - self.sums)
        self.pair_counts = N - np.arange(N)
        self.momentum = {}
        for parity in (1, -1):
            mode = np.arange(N)
            shift = 0.5 if parity == 1 else 0.0
            k = 2 * np.pi * (mode - N // 2 + shift) / N
            opposite = (2 * (N // 2) - mode - int(2 * shift)) % N
            special = mode == opposite
            sine = np.sin(k)
            sine[special] = 0.0
            phase = np.exp(1j * k[0] * half_radius)
            self.momentum[parity] = sine, np.cos(k), opposite, special, phase

    def sector(self, a, g, d, h, parity):
        sine, cosine, opposite, special, phase = self.momentum[parity]
        xi = J * cosine - h
        pairing = (-g + 1j * a) * sine
        block_energy = np.hypot(xi, np.abs(pairing))
        epsilon = 2 * (block_energy + d * sine)
        epsilon[special] = 2 * xi[special]
        occupied = (epsilon < 0).astype(int)
        if (-1) ** int(occupied.sum()) != parity:
            index = np.argmin(np.abs(epsilon))
            occupied[index] = 1 - occupied[index]
        energy = float(epsilon @ (occupied - 0.5))
        unblocked = 1 - occupied - occupied[opposite]
        imbalance = occupied - occupied[opposite]
        xi_ratio = np.divide(xi, block_energy, out=np.ones_like(xi),
                             where=block_energy > 0)
        n_k = (1 + imbalance - unblocked * xi_ratio) / 2
        p_k = np.divide(unblocked * pairing, 2 * block_energy,
                        out=np.zeros_like(pairing), where=block_energy > 0)
        n_k[special] = occupied[special]
        G = phase * np.fft.ifft(n_k)[:len(phase)]
        P = phase.conj() * np.fft.fft(p_k)[:len(phase)] / self.N
        return energy, G, P

    def transverse(self, blocks, rotation):
        rotated = rotation @ blocks @ rotation.T
        entries = rotated[np.maximum(self.distances, 0),
                          self.species[:, None], self.species[None, :]]
        upper = np.triu(entries, 1)
        wick = upper - upper.T
        try:
            values = self.stagger * prefix_pfaffians(wick)
        except np.linalg.LinAlgError:
            values = np.full(self.N // 2, np.nan)
        if not np.isfinite(values).all() or np.max(np.abs(values)) > 1 + 1e-8:
            # 罕见的病态 Schur 补改用逐距离的带主元分解。
            values = self.stagger * np.array(
                [pfaffian(wick[:n, :n]) for n in range(2, self.N + 1, 2)]
            )
        return values

    def correlations(self, alpha, h):
        """主轴基下的 (C_x'x', C_y'y', C_zz)，对称关联满足 C(N-r)=C(r)。"""
        a, g, d = J * GAMMA_XY, GAMMA * (1 + alpha), GAMMA * (1 - alpha)
        even = self.sector(a, g, d, h, +1)
        odd = self.sector(a, g, d, h, -1)
        gap = abs(even[0] - odd[0])
        tolerance = 128 * np.finfo(float).eps * max(1.0, abs(even[0]), abs(odd[0]))
        parity = +1 if even[0] <= odd[0] + tolerance else -1
        energy, G, P = even if parity == +1 else odd

        # 将 A=c†+c、B=c†-c 的四类收缩重排为 Hermitian Majorana 的实块。
        blocks = np.empty((len(G), 2, 2))
        blocks[:, 0, 0] = -2 * (G.imag + P.imag)
        blocks[:, 1, 1] = -2 * (G.imag - P.imag)
        blocks[:, 0, 1] = 2 * (G.real + P.real)
        blocks[:, 1, 0] = 2 * (P.real - G.real)
        blocks[0, 0, 1] -= 1
        blocks[0, 1, 0] += 1
        angle = 0.5 * np.arctan2(g, a)
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, s], [-s, c]])
        half = np.empty((len(G), 3))
        half[1:, 0] = self.transverse(blocks, axes)
        hard_rotation = np.array([[-s, c], [-c, -s]])
        half[1:, 1] = self.transverse(blocks, hard_rotation)
        half[1:, 2] = 4 * (np.abs(P[1:])**2 - np.abs(G[1:])**2)
        half[0] = 1, 1, 1 - (1 - 2 * G[0].real)**2
        return half[self.fold], axes, parity, energy, gap

    def coefficients(self, corr):
        """K(q) 的三个主轴分量作为精确余弦多项式。

        cos(qi)cos(qj)=[cos(q(i-j))+cos(q(i+j))]/2。
        第二项按 i+j 收集，固定 i+j 时，|i-j| 同奇偶。
        """
        coefficients = np.zeros((2 * self.N + 1, 3))
        coefficients[:self.N] = self.pair_counts[:, None] * corr
        coefficients[0] *= 0.5
        sums = corr.copy()
        sums[0::2] = np.cumsum(corr[0::2], axis=0) - corr[0] / 2
        sums[1::2] = np.cumsum(corr[1::2], axis=0)
        coefficients[self.sums] += sums[self.sum_cutoff]
        return coefficients

    def optimize_q(self, coef):
        """连续 q 最大值，二阶导上界控制网格间遗漏的峰高。"""
        segments = self.grid_intervals
        values_q = np.linspace(0.0, np.pi, segments + 1)
        padded = np.zeros((segments + 1, 3))
        padded[:len(coef)] = coef / 2
        padded[0] *= 2
        grid = dct(padded, type=1, axis=0)
        row, axis = np.unravel_index(grid.argmax(), grid.shape)
        best, q_best, axis_best = grid[row, axis], values_q[row], axis
        tolerance = 5e-9 * max(1.0, best)
        curvature = (self.harmonics**2) @ np.abs(coef)

        def at(q, j):
            return np.cos(q * self.harmonics) @ coef[:, j]

        # 线性插值误差 ≤ max|K''| (q_R-q_L)^2/8。只细化仍可能获胜的区间。
        bound = np.maximum(grid[:-1], grid[1:]) + curvature * (np.pi / segments)**2 / 8
        rows, axes = np.nonzero(bound > best + tolerance)
        pending = [(values_q[i], values_q[i + 1], grid[i, j], grid[i + 1, j], j)
                   for i, j in zip(rows, axes)]
        for left, right, _, _, j in pending:
            fit = minimize_scalar(lambda q: -at(q, j), bounds=(left, right),
                                  method="bounded", options={"xatol": 1e-12})
            if -fit.fun > best + 1e-12:
                best, q_best, axis_best = -fit.fun, fit.x, j
        while pending:
            left, right, f_left, f_right, j = pending.pop()
            if max(f_left, f_right) + curvature[j] * (right - left)**2 / 8 <= best + tolerance:
                continue
            middle = (left + right) / 2
            value = at(middle, j)
            if value > best + 1e-12:
                best, q_best, axis_best = value, middle, j
            pending.extend(((left, middle, f_left, value, j),
                            (middle, right, value, f_right, j)))
        return best, q_best, axis_best

    def evaluate(self, alpha, h):
        corr, axes, parity, energy, gap = self.correlations(alpha, h)
        value, q, axis = self.optimize_q(self.coefficients(corr))
        direction = np.r_[axes[axis], 0.] if axis < 2 else np.array([0., 0., 1.])
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        return np.array([value, q / np.pi, *direction, parity, energy, gap])


@lru_cache(maxsize=None)
def calculator(N, q_samples_per_site):
    return XYGammaQFI(N, q_samples_per_site)


def evaluate_many(job):
    N, q_samples, points = job
    solver = calculator(N, q_samples)
    return np.array([solver.evaluate(alpha, h) for alpha, h in points])


def phase_boundary_samples(data):
    """在图一三条解析相界上等距取内点，跳过三相交点和扫描端点。"""
    j, anisotropy_squared, exchange_squared = _phase_parameters(data)
    alpha_min, alpha_max = data["alpha"][[0, -1]]
    h_min, h_max = data["h"][[0, -1]]
    alpha_c = -anisotropy_squared / exchange_squared
    vertical = [(alpha_c, h) for h in np.linspace(h_min, j, 5)[1:-1]]
    horizontal = [(alpha, j) for alpha in np.linspace(alpha_c, alpha_max, 5)[1:-1]]
    curved = [(alpha, np.sqrt(j**2 - anisotropy_squared - exchange_squared * alpha))
              for alpha in np.linspace(alpha_min, alpha_c, 5)[1:-1]]
    groups = ("AF-Chiral", "AF-PM", "Chiral-PM")
    coordinates = [(group, alpha, h)
                   for group, points in zip(groups, (vertical, horizontal, curved))
                   for alpha, h in points]
    if not all(alpha_min < alpha < alpha_max and h_min < h < h_max
               for _, alpha, h in coordinates):
        raise ValueError("当前相图范围须包含三条相界的内点。")
    return [(f"B{i}", *point) for i, point in enumerate(coordinates, start=1)]


def boundary_results(samples, scaling):
    ids, groups, alphas, fields = zip(*samples)
    return dict(
        boundary_ids=np.array(ids), boundary_groups=np.array(groups),
        boundary_alpha=np.array(alphas), boundary_h=np.array(fields),
        boundary_scaling=scaling,
    )


def compute(args):
    alpha = np.linspace(-1, 1, args.grid_points)
    h = np.linspace(0, 2, args.grid_points)
    model = dict(J=np.array(J), gamma=np.array(GAMMA_XY), Gamma=np.array(GAMMA))
    boundary = phase_boundary_samples(dict(alpha=alpha, h=h, **model))
    cut_alpha = np.linspace(-1, 1, args.cut_points)
    cut_h = np.linspace(0, 2, args.cut_points)
    sample_ids, sample_phase, sample_alpha, sample_h = zip(*SAMPLES)
    fixed_jobs = [(args.N, args.q_samples, [(a, field) for field in h])
                  for a in alpha]
    cut_jobs = [(args.N, args.q_samples, [(ALPHA_FIXED, field) for field in cut_h]),
                (args.N, args.q_samples, [(a, H_FIXED) for a in cut_alpha]),
                (args.N, args.q_samples, [(ALPHA_EXTRA, field) for field in cut_h]),
                (args.N, args.q_samples, [(a, H_EXTRA) for a in cut_alpha])]
    size_points = list(zip(sample_alpha, sample_h))
    size_points.extend((a, field) for _, _, a, field in boundary)
    scale_jobs = [(N, args.q_samples, size_points) for N in args.sizes]
    start = time.perf_counter()
    jobs = scale_jobs + fixed_jobs + cut_jobs
    if args.workers == 1:
        results = list(map(evaluate_many, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(evaluate_many, jobs))
    all_scaling = np.stack(results[:len(scale_jobs)], axis=1)
    scaling = all_scaling[:len(SAMPLES)]
    grid = np.stack(results[len(scale_jobs):-len(cut_jobs)], axis=1)
    cut_vs_h, cut_vs_alpha, cut_vs_h_extra, cut_vs_alpha_extra = results[-len(cut_jobs):]
    return dict(
        alpha=alpha, h=h, grid=grid, cut_alpha=cut_alpha, cut_h=cut_h,
        cut_vs_h=cut_vs_h, cut_vs_alpha=cut_vs_alpha, cut_vs_h_extra=cut_vs_h_extra,
        cut_vs_alpha_extra=cut_vs_alpha_extra, N=np.array(args.N),
        alpha_fixed_extra=np.array(ALPHA_EXTRA), h_fixed_extra=np.array(H_EXTRA),
        q_samples=np.array(args.q_samples), alpha_fixed=np.array(ALPHA_FIXED), h_fixed=np.array(H_FIXED),
        fields=np.array(FIELDS), sizes=np.array(args.sizes), scaling=scaling,
        sample_ids=np.array(sample_ids), sample_phase=np.array(sample_phase),
        sample_alpha=np.array(sample_alpha), sample_h=np.array(sample_h),
        runtime_seconds=np.array(time.perf_counter() - start),
        **model, **boundary_results(boundary, all_scaling[len(SAMPLES):]),
    )


def parameter_cut_data(data):
    """图三和图四共用截线顺序和原始 QFI。"""
    return (
        ("alpha", "h", float(data["h_fixed_extra"]), data["cut_alpha"], data["cut_vs_alpha_extra"]),
        ("h", "alpha", float(data["alpha_fixed"]), data["cut_h"], data["cut_vs_h"]),
        ("alpha", "h", float(data["h_fixed"]), data["cut_alpha"], data["cut_vs_alpha"]),
        ("h", "alpha", float(data["alpha_fixed_extra"]), data["cut_h"], data["cut_vs_h_extra"]),
    )


def finite_difference(x, values):
    """相邻两点的割线斜率，横坐标取区间中点。"""
    step = np.diff(x)
    return x[:-1] + step / 2, np.diff(values) / step


def write_derivative_csv(output, data):
    with (output / "parameter_derivatives.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("N", "parameter", "fixed_parameter", "fixed_value",
                         "x_left", "x_right", "x_midpoint", "F_left", "F_right", "dF_dx"))
        N = int(data["N"])
        for variable, fixed, fixed_value, x, values in parameter_cut_data(data):
            qfi = values[:, 0]
            midpoint, slope = finite_difference(x, qfi)
            writer.writerows(
                (N, variable, fixed, fixed_value, left, right, center, f_left, f_right, rate)
                for left, right, center, f_left, f_right, rate
                in zip(x[:-1], x[1:], midpoint, qfi[:-1], qfi[1:], slope)
            )


def write_csv(output, data):
    def write(name, labels, rows):
        with (output / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow((*labels, *FIELDS))
            writer.writerows(rows)

    write("phase_map.csv", ("N", "alpha", "h"),
          ((int(data["N"]), a, h, *data["grid"][j, i])
           for j, h in enumerate(data["h"]) for i, a in enumerate(data["alpha"])))
    write("size_scaling.csv", ("sample", "phase", "N", "alpha", "h"),
          ((sample, data["sample_phase"][i], N, data["sample_alpha"][i],
            data["sample_h"][i], *data["scaling"][i, j])
           for i, sample in enumerate(data["sample_ids"]) for j, N in enumerate(data["sizes"])))
    write("boundary_scaling.csv", ("sample", "boundary", "N", "alpha", "h"),
          ((sample, data["boundary_groups"][i], N, data["boundary_alpha"][i],
            data["boundary_h"][i], *data["boundary_scaling"][i, k])
           for i, sample in enumerate(data["boundary_ids"]) for k, N in enumerate(data["sizes"])))
    write("parameter_cuts.csv", ("cut", "N", "alpha", "h"),
          ((f"vary_{variable}", int(data["N"]),
            x if variable == "alpha" else fixed_value,
            x if variable == "h" else fixed_value, *row)
           for variable, _, fixed_value, grid, values in parameter_cut_data(data)
           for x, row in zip(grid, values)))

QFI_LABEL = r"$F_Q^{\mathrm{opt}}$"
INK = "#202932"
GUIDE = "#657079"
COLORS = ("#325D87", "#A6522C", "#217866")
MARKERS = ("o", "s", "^")
PHASE_NAMES = {"AF": "Antiferromagnetic", "Chiral": "Chiral", "PM": "Paramagnetic"}
BOUNDARY_NAMES = {
    "AF-Chiral": "AF–chiral boundary",
    "AF-PM": "AF–PM boundary",
    "Chiral-PM": "Chiral–PM boundary",
}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
}


def _model_label(data):
    return (
        rf"$J={float(data['J']):g},\ \gamma={float(data['gamma']):g},"
        rf"\ \Gamma={float(data['Gamma']):g}$"
    )


def _export(figure, directory, stem):
    for extension in ("pdf", "png", "svg"):
        figure.savefig(directory / f"{stem}.{extension}", dpi=600, facecolor="white")


def _phase_parameters(data):
    j = float(data["J"])
    gamma = float(data["gamma"])
    exchange = float(data["Gamma"])
    return j, (j * gamma) ** 2, 4 * exchange**2


def _draw_phase_boundaries(ax, data):
    j, anisotropy_squared, exchange_squared = _phase_parameters(data)
    alpha_min, alpha_max = ax.get_xlim()
    alpha_c = -anisotropy_squared / exchange_squared if exchange_squared else -np.inf
    outline = [path_effects.withStroke(linewidth=2.3, foreground="white", alpha=0.75)]
    boundary = dict(color=INK, linewidth=1.05, zorder=3, path_effects=outline)

    if alpha_min < alpha_c:
        alpha_left = np.linspace(alpha_min, min(alpha_max, alpha_c), 240)
        h_critical = np.sqrt(j**2 - anisotropy_squared - exchange_squared * alpha_left)
        ax.plot(alpha_left, h_critical, **boundary)
    if alpha_c < alpha_max:
        ax.plot([max(alpha_min, alpha_c), alpha_max], [j, j], **boundary)
    if alpha_min < alpha_c < alpha_max:
        ax.plot([alpha_c, alpha_c], [max(0, ax.get_ylim()[0]), j], **boundary)


def _phase_map(plt, data):
    size = int(data["N"])
    alpha = data["alpha"]
    field = data["h"]
    figure, ax = plt.subplots(figsize=(5.55, 4.2), layout="constrained")
    values = data["grid"][..., 0]
    log_scale = mpl.colors.LogNorm(vmin=np.min(values[values > 0]) * 0.9,
                                   vmax=max(size**2, np.max(values)))
    mesh = ax.pcolormesh(
        alpha, field, values, cmap="cividis",
        norm=log_scale, shading="nearest", rasterized=True,
    )
    colorbar = figure.colorbar(mesh, ax=ax, pad=0.028, label=QFI_LABEL)
    colorbar.outline.set_linewidth(0.55)
    ax.set(xlabel=r"$\alpha$", ylabel=r"$h$",
           xlim=(alpha[0], alpha[-1]), ylim=(field[0], field[-1]))
    ax.set_xticks(np.linspace(alpha[0], alpha[-1], 5))
    ax.set_yticks(np.linspace(field[0], field[-1], 5))
    colorbar.locator = LogLocator(base=10, subs=(1, 2, 5))
    colorbar.formatter = FuncFormatter(lambda value, _: f"{value:g}")
    colorbar.update_ticks()
    ax.set_title(_model_label(data) + rf"$\qquad N={size}$", loc="left", pad=8)
    _draw_phase_boundaries(ax, data)

    def text_color(x, y):
        col = np.abs(alpha - x).argmin()
        row = np.abs(field - y).argmin()
        rgb = np.asarray(mesh.cmap(mesh.norm(values[row, col]))[:3])
        linear_rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        luminance = np.dot(linear_rgb, (0.2126, 0.7152, 0.0722))
        return "white" if luminance < 0.23 else INK

    for x, y, phase in ((0.73, 0.10, "AF"), (0.12, 0.10, "Chiral"), (0.74, 0.73, "PM")):
        alpha_at_label = alpha[0] + x * (alpha[-1] - alpha[0])
        field_at_label = field[0] + y * (field[-1] - field[0])
        ax.text(x, y, PHASE_NAMES[phase], transform=ax.transAxes, ha="center", va="center",
                fontsize=8, weight="semibold", zorder=4,
                color=text_color(alpha_at_label, field_at_label))

    for label, x, y in zip(data["sample_ids"], data["sample_alpha"], data["sample_h"]):
        idx = int(str(label)[1:]) - 1
        ax.scatter(x, y, marker=MARKERS[idx], s=27, facecolor="white", edgecolor=INK,
                   linewidth=0.75, zorder=5)
        near_left = x < alpha[0] + 0.13 * (alpha[-1] - alpha[0])
        dx, dy = (6, 5) if near_left else (6, 0)
        ax.annotate(str(label), (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="left", va="center", fontsize=7.5, weight="bold", zorder=6,
                    color=text_color(x, y))
    for label, group, x, y in zip(data["boundary_ids"], data["boundary_groups"],
                                  data["boundary_alpha"], data["boundary_h"]):
        ax.scatter(x, y, marker="D", s=33, facecolor="#F3C17B", edgecolor=INK,
                   linewidth=0.85, zorder=7)
        offset = {"AF-Chiral": (-7, 0), "AF-PM": (0, 8), "Chiral-PM": (-4, 9)}[group]
        align = "right" if group == "AF-Chiral" else "center"
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    ha=align, va="center", fontsize=7.5, weight="bold", color=INK, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.13", facecolor="white",
                              edgecolor="none", alpha=0.9))
    return figure


def _grid(ax):
    ax.grid(axis="y", which="major", color="#E3E8EB", linewidth=0.65)
    ax.set_axisbelow(True)


def _panel_label(ax, label):
    ax.text(0, 1.07, label, transform=ax.transAxes, fontsize=10, weight="bold", va="baseline")


def _size_scaling(plt, data, *, on_boundary=False):
    sizes = np.asarray(data["sizes"])
    if on_boundary:
        values = data["boundary_scaling"][..., 0]
        group_values = data["boundary_groups"]
        ids, alphas, fields = (data["boundary_ids"], data["boundary_alpha"], data["boundary_h"])
        groups = (
            ("AF-Chiral", BOUNDARY_NAMES["AF-Chiral"], sizes, r"$F_Q^{\mathrm{opt}}/N$"),
            ("AF-PM", BOUNDARY_NAMES["AF-PM"], sizes**0.75, r"$F_Q^{\mathrm{opt}}/N^{3/4}$"),
            ("Chiral-PM", BOUNDARY_NAMES["Chiral-PM"], 1, QFI_LABEL),
        )
    else:
        values = data["scaling"][..., 0]
        group_values = data["sample_phase"]
        ids, alphas, fields = data["sample_ids"], data["sample_alpha"], data["sample_h"]
        groups = (
            ("AF", PHASE_NAMES["AF"], sizes, r"$F_Q^{\mathrm{opt}}/N$"),
            ("Chiral", PHASE_NAMES["Chiral"], np.sqrt(sizes), r"$F_Q^{\mathrm{opt}}/\sqrt{N}$"),
            ("PM", PHASE_NAMES["PM"], 1, QFI_LABEL),
        )
    dense = len(sizes) > 40
    figure, axes = plt.subplots(1, 3, sharex=True,
                                figsize=(7.2, 2.92), layout="constrained")
    tick_step = (int(sizes[-1]) + 3) // 4
    ticks = tick_step * np.arange(5)
    for ax, letter, (group, title, divisor, ylabel) in zip(axes, "abc", groups):
        indices = np.flatnonzero(group_values == group)
        scaled = values[indices] / divisor
        ax.set(xscale="linear", yscale="linear", xlabel=r"Ring size $N$", ylabel=ylabel,
               xlim=(0, ticks[-1] * 1.05), ylim=(0, max(1, np.max(scaled) * 1.12)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_title(title, pad=9)
        _panel_label(ax, letter)
        _grid(ax)

        for idx, (sample, series) in enumerate(zip(indices, scaled)):
            alpha, h = alphas[sample], fields[sample]
            label = rf"{ids[sample]}  $({alpha:.4g},\,{h:.4g})$"
            ax.plot(sizes, series, color=COLORS[idx], marker=MARKERS[idx],
                    linewidth=0.75 if dense else 1.15, markersize=1.5 if dense else 3.6,
                    markeredgewidth=0 if dense else 0.45, markeredgecolor="white",
                    label=label, zorder=3)

        ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.995), borderaxespad=0.1,
                  handlelength=1.65, handletextpad=0.6, labelspacing=0.38,
                  markerscale=2.6 if dense else 1)

    axes[0].set_xticks(ticks)
    return figure


def _cut_figure(plt, data, *, derivative):
    j, anisotropy_squared, exchange_squared = _phase_parameters(data)
    figure, axes = plt.subplots(1, 4, figsize=(10.4, 2.91), layout="constrained")
    symbols = {"h": "h", "alpha": r"\alpha"}
    for ax, letter, (variable, fixed, fixed_value, x, values) in zip(
        axes, "abcd", parameter_cut_data(data)
    ):
        variable_symbol, fixed_symbol = symbols[variable], symbols[fixed]
        if variable == "h":
            discriminant = anisotropy_squared + exchange_squared * fixed_value
            boundary = float(np.sqrt(j**2 - min(0, discriminant)))
            boundary_label = r"$h_c$"
        else:
            boundary = ((min(0, j**2 - fixed_value**2) - anisotropy_squared) / exchange_squared
                        if exchange_squared else None)
            boundary_label = r"$\alpha_c$"

        plotted_x, y = x, values[:, 0]
        ylabel = QFI_LABEL
        if derivative:
            plotted_x, y = finite_difference(x, y)
            ylabel = rf"$\mathrm{{d}}F_Q^{{\mathrm{{opt}}}}/\mathrm{{d}}{variable_symbol}$"
            ax.axhline(0, color=GUIDE, linewidth=0.65, zorder=1)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
            ax.yaxis.set_offset_position("right")
        else:
            ax.set_ylim(0, np.max(y) * 1.13)
        ax.plot(plotted_x, y, linewidth=0.9 if derivative else 1.25, color=COLORS[0], zorder=3)
        ax.set(xlabel=f"${variable_symbol}$", ylabel=ylabel, xlim=(x[0], x[-1]))
        ax.set_title(rf"${fixed_symbol}={fixed_value:g}\qquad N={int(data['N'])}$", pad=8)
        _panel_label(ax, letter)
        _grid(ax)
        if boundary is not None and x[0] < boundary < x[-1]:
            ax.axvline(boundary, color=GUIDE, linewidth=0.9, linestyle=(0, (3, 2)), zorder=2)
            label_offset = 9 if derivative else 4
            ax.annotate(boundary_label, (boundary, 0.93), xycoords=ax.get_xaxis_transform(),
                        xytext=(label_offset, 0), textcoords="offset points", color=GUIDE, va="center")
        if derivative and variable == "alpha":
            # 保留主图的完整纵轴，用线性纵轴局部放大较小的变化。
            zoom_limit = max(1.0, np.quantile(np.abs(y), 0.97))
            if np.max(np.abs(y)) > 20 * zoom_limit:
                inset = ax.inset_axes([0.49, 0.39, 0.49, 0.37])
                inset.plot(plotted_x, y, linewidth=0.8, color=COLORS[0])
                inset.axhline(0, color=GUIDE, linewidth=0.5)
                inset.set(xlim=(x[0], x[-1]), ylim=(-zoom_limit, zoom_limit))
                inset.set_title("Vertical zoom", fontsize=6.5, loc="left", pad=2)
                inset.tick_params(labelsize=6, length=2)
                inset.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
                inset.yaxis.get_offset_text().set_fontsize(6)
                inset.xaxis.set_major_locator(MaxNLocator(3))
                inset.yaxis.set_major_locator(MaxNLocator(3))
    return figure


def plot_results(data, output):
    """绘制相图、相区及相界尺寸标度、参数截线与一阶差分。"""
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        for stem, draw in (
            ("01_phase_map", _phase_map),
            ("02_size_scaling", _size_scaling),
            ("03_parameter_cuts", lambda plt, data: _cut_figure(plt, data, derivative=False)),
            ("04_parameter_derivatives", lambda plt, data: _cut_figure(plt, data, derivative=True)),
            ("05_boundary_scaling", lambda plt, data: _size_scaling(plt, data, on_boundary=True)),
        ):
            figure = draw(plt, data)
            try:
                _export(figure, output, stem)
            finally:
                plt.close(figure)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=256, help="相图和截线的偶数链长")
    parser.add_argument("--grid-points", type=int, default=161)
    parser.add_argument("--cut-points", type=int, default=801)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES,
                        help="图二和图五的链长，默认取 32 到 512 之间的每个偶数")
    parser.add_argument("--q-samples", type=int, default=32, help="每格点的初始 q 区间数")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path, help="为图片和数据指定同一输出目录")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if any(N < 4 or N % 2 for N in (args.N, *args.sizes)):
        parser.error("链长须为不小于 4 的偶数。")
    if min(args.grid_points, args.cut_points, args.q_samples) < 3 or args.workers < 1:
        parser.error("网格点数及 q 区间数须至少为 3，workers 须为正数。")
    args.sizes = sorted(set(args.sizes))
    data_output = args.output or Path(__file__).resolve().parent / "results"
    figure_output = args.output or FIGURE_OUTPUT
    archive = data_output / "qfi_data.npz"
    if args.plot_only:
        with np.load(archive, allow_pickle=False) as saved:
            data = dict(saved)
        missing_cut = "cut_vs_h_extra" not in data or "cut_vs_alpha_extra" not in data
        if "cut_vs_h_extra" not in data:
            print(f"补算 α={ALPHA_EXTRA:g} 的截线，N={int(data['N'])}。", flush=True)
            points = [(ALPHA_EXTRA, field) for field in data["cut_h"]]
            data["cut_vs_h_extra"] = evaluate_many(
                (int(data["N"]), int(data["q_samples"]), points)
            )
            data["alpha_fixed_extra"] = np.array(ALPHA_EXTRA)
        if "cut_vs_alpha_extra" not in data:
            print(f"补算 h={H_EXTRA:g} 的截线，N={int(data['N'])}。", flush=True)
            points = [(alpha, H_EXTRA) for alpha in data["cut_alpha"]]
            data["cut_vs_alpha_extra"] = evaluate_many(
                (int(data["N"]), int(data["q_samples"]), points)
            )
            data["h_fixed_extra"] = np.array(H_EXTRA)
        missing_boundary = "boundary_scaling" not in data
        if missing_boundary:
            if (float(data["J"]), float(data["gamma"]), float(data["Gamma"])) != (J, GAMMA_XY, GAMMA):
                parser.error("请使脚本中的耦合常数与归档一致，再补算相界。")
            boundary = phase_boundary_samples(data)
            points = [(alpha, h) for _, _, alpha, h in boundary]
            jobs = [(int(N), int(data["q_samples"]), points) for N in data["sizes"]]
            print(f"补算 {len(boundary)} 个相界点，共 {len(jobs)} 个链长。", flush=True)
            if args.workers == 1:
                results = list(map(evaluate_many, jobs))
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    results = list(pool.map(evaluate_many, jobs))
            data.update(boundary_results(boundary, np.stack(results, axis=1)))
        if missing_cut or missing_boundary:
            write_csv(data_output, data)
            np.savez_compressed(archive, **data)
    else:
        print(f"Computing {args.grid_points**2} map points, "
              f"{4*args.cut_points} cut points and {2*len(SAMPLES)*len(args.sizes)} size points.",
              flush=True)
        data = compute(args)
        data_output.mkdir(parents=True, exist_ok=True)
        write_csv(data_output, data)
        np.savez_compressed(archive, **data)
        print(f"Computed in {float(data['runtime_seconds']):.1f} s.", flush=True)
    write_derivative_csv(data_output, data)
    plot_results(data, figure_output)
    print(f"图片保存目录 {figure_output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
