r"""绘制谱宽归一化的 XY–Gamma 周期链相图和有限尺寸标度。

运行：python phase.py
重画已保存的数据：python phase.py --plot-only
跳过参数截线及有限差分：python phase.py --cut-points 0

在全部相容调制 q=2πm/N（0≤m≤N/2）及共同自旋轴上，最大化
F̃_Q=(N/Σ_j|cos(qj)|)^2 F_Q。CSV 同时保留原始 QFI 的独立最优值。
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
from xy_gamma_core import XYGammaQFI


J, GAMMA_XY, GAMMA = 1.0, 0.6, 0.6
DEFAULT_SIZES = (32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 288, 320,
                 352, 384, 416, 448, 480, 512)
SAMPLES = (
    ("A1", "AFM", 0.50, 0.35), ("A2", "AFM", 0.00, 0.65),
    ("A3", "AFM", -0.15, 0.80), ("C1", "Chiral", -0.50, 0.40),
    ("C2", "Chiral", -0.75, 0.82), ("C3", "Chiral", -0.95, 1.24),
    ("P1", "PM", -0.70, 1.65), ("P2", "PM", 0.00, 1.32),
    ("P3", "PM", 0.50, 1.80),
)
CUTS = (("alpha", "h", 1.2), ("h", "alpha", -0.5),
        ("alpha", "h", 0.4), ("h", "alpha", 0.5))
FIELDS = ("F_normalized_max", "q_star_over_pi", "n_x", "n_y", "n_z",
          "parity", "energy", "sector_gap", "F_raw_max", "q_raw_over_pi")
PHASE_GROUPS = (
    ("AFM", "Antiferromagnetic", 2.0, "2"),
    ("Chiral", "Chiral", 1.5, "3/2"),
    ("PM", "Paramagnetic", 1.0, "1"),
)
BOUNDARY_GROUPS = (
    ("AFM–Chiral", "AFM–chiral boundary", 2.0, "2"),
    ("AFM–PM", "AFM–PM boundary", 1.75, "7/4"),
    ("Chiral–PM", "Chiral–PM boundary", 1.0, "1"),
)
QFI_LABEL = r"$\widetilde F_Q^{\mathrm{max}}$"
INK = "#202932"
COLORS = ("#325D87", "#A6522C", "#217866")
MARKERS = ("o", "s", "^")


def critical_alpha():
    return -J**2 * GAMMA_XY**2 / (4 * GAMMA**2)


def critical_h(alpha):
    return np.sqrt(J**2 * (1 - GAMMA_XY**2) - 4 * alpha * GAMMA**2)


def boundary_samples():
    alpha_c = critical_alpha()
    return (
        ("B1", "AFM–Chiral", alpha_c, 0.25),
        ("B2", "AFM–Chiral", alpha_c, 0.5),
        ("B3", "AFM–Chiral", alpha_c, 0.75),
        ("B4", "AFM–PM", 0.0625, J),
        ("B5", "AFM–PM", 0.375, J),
        ("B6", "AFM–PM", 0.6875, J),
        ("B7", "Chiral–PM", -0.8125, critical_h(-0.8125)),
        ("B8", "Chiral–PM", -0.625, critical_h(-0.625)),
        ("B9", "Chiral–PM", -0.4375, critical_h(-0.4375)),
    )


@lru_cache(maxsize=3)
def calculator(size):
    return XYGammaQFI(size, J=J, gamma=GAMMA_XY, Gamma=GAMMA)


def evaluate_many(job):
    size, points = job
    solver = calculator(size)
    return np.asarray([solver.evaluate(alpha, field) for alpha, field in points])


def compute(args):
    alphas = np.linspace(-1, 1, args.grid_points)
    fields = np.linspace(0, 2, args.grid_points)
    boundary = boundary_samples()
    sample_points = [(alpha, h) for _, _, alpha, h in (*SAMPLES, *boundary)]
    scale_jobs = [(size, sample_points) for size in args.sizes]
    grid_jobs = [(args.N, [(alpha, h) for h in fields]) for alpha in alphas]
    cut_jobs = []
    cut_grids = []
    for variable, _, fixed_value in CUTS if args.cut_points else ():
        span = (-1, 1) if variable == "alpha" else (0, 2)
        values = np.linspace(*span, args.cut_points)
        points = [(value, fixed_value) if variable == "alpha" else (fixed_value, value)
                  for value in values]
        cut_grids.append(values)
        cut_jobs.append((args.N, points))

    jobs = grid_jobs + scale_jobs + cut_jobs
    start = time.perf_counter()
    done = []
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        results = pool.map(evaluate_many, jobs) if pool else map(evaluate_many, jobs)
        for index, result in enumerate(results, 1):
            done.append(result)
            if index % 10 == 0 or index == len(jobs):
                print(f"已完成 {index}/{len(jobs)} 批，耗时 {time.perf_counter() - start:.1f} s",
                      flush=True)
    finally:
        if pool:
            pool.shutdown()
    split_at = len(grid_jobs)
    size_end = split_at + len(scale_jobs)
    return {
        "N": np.asarray(args.N), "sizes": np.asarray(args.sizes),
        "alpha": alphas, "h": fields, "J": np.asarray(J),
        "gamma": np.asarray(GAMMA_XY), "Gamma": np.asarray(GAMMA),
        "grid": np.stack(done[:split_at], axis=1),
        "scaling": np.stack(done[split_at:size_end], axis=1),
        "cut_grids": np.asarray(cut_grids), "cuts": np.asarray(done[size_end:]),
        "computed_fields": np.asarray(FIELDS),
    }


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def save_data(directory, data):
    n_map = int(data["N"])
    sizes = data["sizes"]
    write_csv(directory / "phase_map.csv", ("N", "alpha", "h", *FIELDS), (
        (n_map, alpha, h, *data["grid"][j, i])
        for j, h in enumerate(data["h"]) for i, alpha in enumerate(data["alpha"])
    ))
    for samples, indices, name in (
        (SAMPLES, range(len(SAMPLES)), "size_scaling.csv"),
        (boundary_samples(), range(len(SAMPLES), 2 * len(SAMPLES)), "boundary_scaling.csv"),
    ):
        write_csv(directory / name, ("sample", "group", "N", "alpha", "h", *FIELDS), (
            (sample, group, N, alpha, h, *data["scaling"][index, j])
            for index, (sample, group, alpha, h) in zip(indices, samples)
            for j, N in enumerate(sizes)
        ))

    rows = []
    for sample_row, scaling in zip((*SAMPLES, *boundary_samples()), data["scaling"]):
        fit_mask = sizes >= sizes[-1] / 2
        if fit_mask.sum() < 3:
            fit_mask = np.arange(len(sizes)) >= len(sizes) - 3
        fitted = np.polyfit(np.log(sizes[fit_mask]), np.log(scaling[fit_mask, 0]), 1)[0]
        raw_fit = np.polyfit(np.log(sizes[fit_mask]), np.log(scaling[fit_mask, 8]), 1)[0]
        pair_indices = np.where(2 * sizes == sizes[-1])[0]
        doubling = (np.log(scaling[-1, 0] / scaling[pair_indices[0], 0]) / np.log(2)
                    if pair_indices.size else "")
        rows.append((*sample_row, sizes[fit_mask][0], sizes[-1], int(fit_mask.sum()),
                     fitted, raw_fit, doubling, scaling[-1, 1]))
    write_csv(directory / "effective_exponents.csv",
              ("sample", "group", "alpha", "h", "N_fit_min", "N_fit_max", "fit_points",
               "beta_normalized_OLS", "beta_raw_OLS", "beta_normalized_doubling",
               "last_q_star_over_pi"), rows)

    if not len(data["cuts"]):
        return
    write_csv(directory / "parameter_cuts.csv", ("vary", "N", "alpha", "h", *FIELDS), (
        (variable, n_map, x if variable == "alpha" else fixed_value,
         x if variable == "h" else fixed_value, *row)
        for (variable, _, fixed_value), grid, values in zip(CUTS, data["cut_grids"], data["cuts"])
        for x, row in zip(grid, values)
    ))
    write_csv(directory / "parameter_derivatives.csv",
              ("vary", "fixed_parameter", "fixed_value", "N", "x_midpoint", "dF_normalized_dx"), (
        (variable, fixed, fixed_value, n_map, x, derivative)
        for (variable, fixed, fixed_value), grid, values in zip(CUTS, data["cut_grids"], data["cuts"])
        for x, derivative in zip((grid[1:] + grid[:-1]) / 2, np.diff(values[:, 0]) / np.diff(grid))
    ))


def export(fig, directory, stem):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=350, facecolor="white")


def model_label():
    return rf"$J={J:g},\ \gamma={GAMMA_XY:g},\ \Gamma={GAMMA:g}$"


def plot_map(plt, data, directory):
    from matplotlib.colors import LogNorm
    from matplotlib.patheffects import withStroke

    fig, ax = plt.subplots(figsize=(5.65, 4.25), layout="constrained")
    alpha, field = data["alpha"], data["h"]
    colors = data["grid"][..., 0]
    map_artist = ax.pcolormesh(alpha, field, colors, shading="nearest", cmap="cividis",
                               norm=LogNorm(vmin=colors.min(), vmax=colors.max()), rasterized=True)
    fig.colorbar(map_artist, ax=ax, label=QFI_LABEL)
    alpha_c = critical_alpha()
    alpha_curve = np.linspace(alpha[0], alpha_c, 401)
    for line_x, line_y in (([alpha_c, alpha_c], [0, J]), ([alpha_c, alpha[-1]], [J, J]),
                           (alpha_curve, critical_h(alpha_curve))):
        ax.plot(line_x, line_y, color="white", lw=0.85, zorder=3,
                path_effects=[withStroke(linewidth=1.65, foreground=INK)])

    for samples, marker, fill in ((SAMPLES, "o", "#F5F8F9"),
                                   (boundary_samples(), "D", "#F6C086")):
        for name, group, a, h in samples:
            ax.scatter(a, h, s=29, marker=marker, facecolor=fill, edgecolor=INK,
                       linewidth=0.8, zorder=4)
            dx, dy = (4, 3) if group not in ("AFM–Chiral", "Chiral–PM") else (-14, 4)
            ax.annotate(name, (a, h), xytext=(dx, dy), textcoords="offset points",
                        color="white", fontsize=6.5, weight="bold", zorder=5,
                        path_effects=[withStroke(linewidth=1.7, foreground=INK)])
    for a, h, label, color in ((-0.72, 1.82, "PM", "white"), (0.62, 0.15, "AFM", INK),
                               (-0.81, 0.18, "Chiral", "white")):
        ax.text(a, h, label, color=color, weight="bold", fontsize=9, ha="center")
    ax.set(xlim=(alpha[0], alpha[-1]), ylim=(field[0], field[-1]),
           xlabel=r"Exchange parameter $\alpha$", ylabel=r"Magnetic field $h$")
    ax.set_title(model_label() + rf"$\qquad N={int(data['N'])}$", loc="left")
    export(fig, directory, "phase_normalized")
    plt.close(fig)


def plot_scaling(plt, data, directory, *, boundaries=False):
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    if boundaries:
        groups, samples = BOUNDARY_GROUPS, boundary_samples()
        scaling = data["scaling"][len(SAMPLES):]
        stem = "scaling_boundaries_normalized"
    else:
        groups, samples = PHASE_GROUPS, SAMPLES
        scaling = data["scaling"][:len(SAMPLES)]
        stem = "scaling_phases_normalized"
    sizes = data["sizes"]
    fig, axes = plt.subplots(1, 3, sharex=True, figsize=(7.2, 2.75), layout="constrained")
    for axis, panel, (key, title, beta, exponent) in zip(axes, "abc", groups):
        curves = [(point, trace) for point, trace in zip(samples, scaling) if point[1] == key]
        for ((label, _, _, _), curve), color, marker in zip(curves, COLORS, MARKERS):
            axis.plot(sizes, curve[:, 0], color=color, label=label, marker=marker, ms=3.0, lw=0.95)
        guide = min(curve[0, 0] for _, curve in curves) * 0.75 * (sizes / sizes[0])**beta
        axis.plot(sizes, guide, "--", color="#69747E", lw=0.95, label=rf"$N^{{{exponent}}}$")
        axis.set(xscale="log", yscale="log", xlabel=r"Ring size $N$")
        major = [integer for integer in (32, 64, 128, 256, 512, 1024) if sizes[0] <= integer <= sizes[-1]]
        if not major:
            major = [int(sizes[0]), int(sizes[-1])]
        axis.xaxis.set_major_locator(FixedLocator(major))
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.tick_params(axis="x", which="minor", bottom=False)
        axis.margins(x=0.035, y=0.08)
        axis.grid(axis="y", which="major", color="#DCE4EA", lw=0.45)
        axis.set_axisbelow(True)
        axis.set_title(title, loc="left", pad=5, fontsize=7.5)
        axis.text(-0.12, 1.045, panel, transform=axis.transAxes, fontweight="bold", fontsize=8)
        axis.legend(loc="upper left", fontsize=6, handlelength=1.8)
    axes[0].set_ylabel(QFI_LABEL)
    export(fig, directory, stem)
    plt.close(fig)


def plot_cuts(plt, data, directory):
    symbols = {"alpha": r"\alpha", "h": "h"}
    for derivative, stem in ((False, "parameter_cuts_normalized"),
                             (True, "parameter_derivatives_normalized")):
        fig, axes = plt.subplots(2, 2, figsize=(6.1, 4.3), layout="constrained")
        for ax, panel, cut, grid, values in zip(axes.flat, "abcd", CUTS, data["cut_grids"], data["cuts"]):
            variable, fixed, fixed_value = cut
            y = values[:, 0]
            x = grid
            if derivative:
                y = np.diff(y) / np.diff(x)
                x = (x[1:] + x[:-1]) / 2
            ax.plot(x, y, color=COLORS[0], lw=1.1)
            ax.set_xlabel(f"${symbols[variable]}$")
            ylabel = rf"$\Delta\widetilde F_Q^{{\mathrm{{max}}}}/\Delta {symbols[variable]}$"
            ax.set_ylabel(ylabel if derivative else QFI_LABEL)
            ax.set_title(f"{panel}   ${symbols[fixed]}={fixed_value:g}$", loc="left")
        export(fig, directory, stem)
        plt.close(fig)


def plot_all(data, directory):
    # The CLI is also usable in a sandbox or a headless compute session.
    if "MPLCONFIGDIR" not in os.environ:
        config_directory = directory.parent / ".mplconfig"
        config_directory.mkdir(exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(config_directory)
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    with mpl.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
        "ytick.color": INK, "legend.frameon": False,
    }):
        plot_map(plt, data, directory)
        plot_scaling(plt, data, directory)
        plot_scaling(plt, data, directory, boundaries=True)
        if len(data["cuts"]):
            plot_cuts(plt, data, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--N", type=int, default=256, help="相图和可选截线的链长")
    parser.add_argument("--grid-points", type=int, default=81, help="相图每轴的采样数")
    parser.add_argument("--cut-points", type=int, default=81, help="各截线采样数，0 跳过")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES, help="标度的链长列表")
    parser.add_argument("--workers", type=int, default=1, help="并行任务数量")
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR, help="输出根目录")
    parser.add_argument("--plot-only", action="store_true", help="读取缓存并重画")
    args = parser.parse_args()
    args.sizes = sorted(set(args.sizes))
    if args.N < 4 or args.N % 2 or len(args.sizes) < 3 or any(n < 4 or n % 2 for n in args.sizes):
        parser.error("N 须为不小于 4 的偶数，--sizes 须含至少三个不同的偶数")
    if args.grid_points < 3 or (args.cut_points != 0 and args.cut_points < 3) or args.workers < 1:
        parser.error("相图和截线每轴至少需要 3 点，截线可用 0 跳过，进程数至少为 1")
    data_dir, figure_dir = args.output / "results", args.output / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "normalized_phase.npz"
    if args.plot_only:
        with np.load(archive, allow_pickle=False) as saved:
            data = dict(saved)
        if tuple(data["computed_fields"]) != FIELDS:
            parser.error("数据字段与当前脚本不匹配，请重新计算")
    else:
        data = compute(args)
        np.savez_compressed(archive, **data)
    save_data(data_dir, data)
    plot_all(data, figure_dir)
    print(f"数据：{data_dir.resolve()}\n图件：{figure_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
