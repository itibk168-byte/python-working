import argparse
import csv
from functools import lru_cache
from itertools import combinations
from math import isclose, isfinite, sqrt
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path as PlotPath
import numpy as np


DEFAULT_OUTPUT_DIR = Path(r"D:\python-code\python-working\XY-Gamma3\F_ab\phase")
DEFAULT_FIT_TABLE = Path(__file__).resolve().with_name("seven_point_qfi_fit.csv")


class SamplePoint(NamedTuple):
    h: float
    alpha: float
    color: str
    marker: str


SAMPLE_POINTS = (
    SamplePoint(0.4, -0.5, "#0072B2", "o"),
    SamplePoint(0.4, 0.5, "#D55E00", "s"),
    SamplePoint(1.4, 0.5, "#009E73", "^"),
    SamplePoint(0.4, -0.25, "#8F3B76", "D"),
    SamplePoint(1.0, 0.5, "#B37805", "v"),
    SamplePoint(sqrt(1.36), -0.5, "#4A589A", "P"),
    SamplePoint(1.0, -0.25, "#8C564B", "X"),
)


def read_scaling_exponents(path):
    """读取 phase_N.py 的拟合结果，并核对七个点的坐标。"""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            index = int(row["point"])
            if index in rows:
                raise ValueError(f"拟合表包含重复的点编号 {index}")
            rows[index] = row

    exponents = []
    for index, point in enumerate(SAMPLE_POINTS, 1):
        if index not in rows:
            raise ValueError(f"拟合表缺少第 {index} 个点")
        row = rows[index]
        h_text = (row["h"] or "").strip()
        is_root = h_text.startswith("sqrt(") and h_text.endswith(")")
        h = sqrt(float(h_text[5:-1])) if is_root else float(h_text)
        alpha, exponent = float(row["alpha"]), float(row["a"])
        if not (isclose(h, point.h, rel_tol=1e-9) and isclose(alpha, point.alpha, rel_tol=1e-9)):
            raise ValueError(f"拟合表第 {index} 个点的 (h, alpha) 与相图中的坐标不一致")
        if not isfinite(exponent):
            raise ValueError(f"拟合表第 {index} 个点的 a 必须为有限数值")
        exponents.append(exponent)
    return exponents


def scaling_label(exponent):
    """把拟合指数显示为最接近的简明标度指数。"""
    powers = {1.0: "", 1.5: "^{3/2}", 1.75: "^{7/4}", 2.0: "^2"}
    power = min(powers, key=lambda value: abs(value - exponent))
    return rf"$F_Q^{{\max}}\sim N{powers[power]}$"


def draw_labeled_boundary(ax, alpha, h, labels):
    """沿相界切线排字，并在标签处留出对应长度的线段空隙。"""
    points = np.column_stack((alpha, h))
    screen = ax.transData.transform(points)
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(screen, axis=0), axis=1))]
    renderer = ax.figure.canvas.get_renderer()
    text_halo = [patheffects.withStroke(linewidth=2.4, foreground="#f6faf8")]
    visible = np.ones(len(points), dtype=bool)
    for fraction, label in labels:
        i = round(fraction * (len(points) - 1))
        text = ax.text(*points[i], label, ha="center", va="center", color="#172536",
                       fontsize=11, zorder=5, path_effects=text_halo, rotation_mode="anchor")
        text.set_in_layout(False)
        half_width = text.get_window_extent(renderer).width / 2 + 5 * ax.figure.dpi / 72
        visible &= np.abs(distances - distances[i]) > half_width
        tangent = screen[i + 1] - screen[i - 1]
        text.set_rotation(np.degrees(np.arctan2(tangent[1], tangent[0])))

    line, = ax.plot(*np.where(visible[:, None], points, np.nan).T,
                    color="#26374a", linewidth=0.85, zorder=2.5)
    line.set_path_effects([patheffects.Stroke(linewidth=1.65, foreground="#f6faf8", alpha=0.8),
                           patheffects.Normal()])


def mark_phase_scaling(ax, J, gamma, Gamma, exponents):
    spiral, afm, pm, afm_spiral, afm_pm, spiral_pm, junction = map(scaling_label, exponents)
    alpha_min, alpha_max = ax.get_xlim()
    h_min, h_max = ax.get_ylim()
    field = abs(J)
    drift_scale = 4 * Gamma**2
    alpha_c = -(J * gamma)**2 / drift_scale if drift_scale > 0 else -np.inf

    # 通用参数下保留点位标度。三条相界都在视野中时采用相内和沿线排版。
    if not (alpha_min < alpha_c < alpha_max and h_min < field < h_max):
        for point, exponent in zip(SAMPLE_POINTS, exponents, strict=True):
            ax.annotate(scaling_label(exponent), (point.alpha, point.h), xytext=(8, 8),
                        textcoords="offset points", fontsize=10, color="#172536", zorder=5,
                        path_effects=[patheffects.withStroke(linewidth=2.4, foreground="#f6faf8")])
        return

    # q=0、h=|J| 以及 h²=J²+q 对应三条相界。
    curve_start = max(alpha_min, alpha_c + (field**2 - h_max**2) / drift_scale)
    left_alpha = np.linspace(curve_start, alpha_c, 401)
    critical_field = np.sqrt(field**2 + drift_scale * (alpha_c - left_alpha))
    right_alpha = np.linspace(alpha_c, alpha_max, 401)
    lower_field = np.linspace(h_min, field, 401)
    ax.figure.canvas.draw()
    draw_labeled_boundary(ax, np.full_like(lower_field, alpha_c), lower_field, [(0.61, afm_spiral)])
    draw_labeled_boundary(ax, right_alpha, np.full_like(right_alpha, field), [(0.77, afm_pm)])
    draw_labeled_boundary(ax, left_alpha, critical_field, [(0.32, spiral_pm)])
    ax.annotate(junction, (alpha_c, field), xytext=(10, 11), textcoords="offset points",
                fontsize=11, ha="left", va="bottom", zorder=5,
                bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="none", alpha=0.95),
                arrowprops=dict(arrowstyle="-", color=SAMPLE_POINTS[-1].color,
                                lw=0.9, shrinkA=1, shrinkB=5))

    region_labels = (
        ((alpha_min + alpha_c) / 2, h_min + 0.64 * (field - h_min), "Spiral", spiral, "#ffffff"),
        ((alpha_c + alpha_max) / 2, h_min + 0.59 * (field - h_min), "AFM", afm, "#1b2536"),
        ((alpha_min + alpha_max) / 2, field + 0.68 * (h_max - field), "PM", pm, "#ffffff"),
    )
    for alpha, h, name, label, color in region_labels:
        ax.text(alpha, h, label, ha="center", va="center", fontsize=21, color=color, zorder=4)
        ax.annotate(name, (alpha, h), xytext=(0, 22), textcoords="offset points",
                    ha="center", va="bottom", fontsize=13, fontweight="semibold", color=color, zorder=4)


def ground_state_sector(J, gamma, Gamma, alpha, h, N):
    """Return the ground-state occupation in the lowest-energy parity sector."""
    if N < 2 or N % 2:
        raise ValueError("N 必须是正偶数")

    momenta = np.arange(N)
    grids = (
        2 * np.pi * (momenta - (N - 1) / 2) / N,
        2 * np.pi * (momenta - (N - 2) / 2) / N,
    )
    single = [N // 2 - 1, N - 1]  # 奇宇称扇区的 k=0, pi
    candidates = []

    for parity, k in enumerate(grids):
        xi = J * np.cos(k) - h
        delta = (-Gamma * (1 + alpha) + 1j * J * gamma) * np.sin(k)
        E = np.hypot(xi, np.abs(delta))
        epsilon = 2 * (Gamma * (1 - alpha) * np.sin(k) + E)

        if parity == 1:
            epsilon[single] = 2 * xi[single]

        occupied = (epsilon < 0).astype(int)
        if occupied.sum() % 2 != parity:
            idx = np.argmin(np.abs(epsilon))
            occupied[idx] = 1 - occupied[idx]

        energy = np.dot(epsilon, occupied - 0.5)
        candidates.append((energy, parity, k, xi, delta, E, occupied))

    return min(candidates, key=lambda item: item[0])


def momentum_state(J, gamma, Gamma, alpha, h, N):
    _, parity, k, xi, delta, E, occupied = ground_state_sector(J, gamma, Gamma, alpha, h, N)
    occupied_minus = np.roll(occupied[::-1], -1) if parity else occupied[::-1]
    R = 1 - occupied - occupied_minus
    D = occupied - occupied_minus

    xi_E = np.divide(xi, E, out=np.ones_like(E), where=E > 0)
    delta_E = np.divide(delta, E, out=np.zeros_like(delta), where=E > 0)
    n_k = 0.5 * (1 + D - R * xi_E)
    p_k = 0.5 * R * delta_E

    if parity == 1:
        single = [N // 2 - 1, N - 1]
        n_k[single] = occupied[single]
        p_k[single] = 0

    return n_k, p_k, k


def pfaffian(matrix):
    """用带选主元的消元计算偶阶反对称矩阵的 Pfaffian。"""
    work = matrix.copy()
    result = 1.0 + 0.0j

    for i in range(0, len(work), 2):
        j = i + 1 + np.argmax(np.abs(work[i, i + 1:]))
        if work[i, j] == 0:
            return 0.0j

        if j != i + 1:
            work[[i + 1, j], :] = work[[j, i + 1], :]
            work[:, [i + 1, j]] = work[:, [j, i + 1]]
            result = -result

        pivot = work[i, i + 1]
        result *= pivot
        u = work[i, i + 2:]
        v = work[i + 1, i + 2:]
        work[i + 2:, i + 2:] += (np.outer(v, u) - np.outer(u, v)) / pivot

    return result


def spin_correlations(n_k, p_k, k):
    """返回 Cab，行顺序为 xx, xy, xz, yx, yy, yz, zx, zy, zz。"""
    N = len(k)
    r = np.arange(N // 2 + 1)
    phase = np.exp(1j * r[:, None] * k)
    G = np.sum(phase * n_k, axis=1) / N
    P = np.sum(phase.conj() * p_k, axis=1) / N

    aa = G - G.conj() + P - P.conj()
    ab = -G - G.conj() - P - P.conj()
    ba = G + G.conj() - P - P.conj()
    bb = -G + G.conj() + P - P.conj()
    contractions = np.stack((aa, ab, ba, bb), axis=1).reshape(r.size, 2, 2)

    mz = 1 - 2 * np.mean(n_k)
    contractions[0] = [[1, mz], [-mz, -1]]

    # 算符顺序为 A_0, B_0, A_1, B_1, ...
    size = 2 * r.size
    rows, cols = np.triu_indices(size, k=1)
    values = contractions[cols // 2 - rows // 2, rows % 2, cols % 2]
    matrix = np.zeros((size, size), dtype=complex)
    matrix[rows, cols] = values
    matrix[cols, rows] = -values

    # 固定宇称下，xz、yz、zx、zy 四个分量为零。
    Cab = np.zeros((9, r.size), dtype=complex)
    Cab[:, 0] = [1, 0, 0, 0, 1, 0, 0, 0, 1 - mz**2]
    Cab[8, 1:] = 4 * (np.abs(P[1:])**2 - np.abs(G[1:])**2)

    # 将 A_0、B_0 放到最后，复用中间格点的成对消元。
    order = np.r_[np.arange(2, size), 0, 1]
    work = matrix[np.ix_(order, order)]
    prefactor = 1.0 + 0.0j

    for distance in range(1, r.size):
        left = 2 * (distance - 1)
        Cab[0, distance] = prefactor * work[-1, left]
        Cab[4, distance] = -prefactor * work[-2, left + 1]
        Cab[1, distance] = Cab[3, distance] = 0.5j * prefactor * (
            work[-1, left + 1] + work[-2, left]
        )

        if distance == r.size - 1:
            break

        pivot = work[left, left + 1]
        tail = left + 2
        u, v = work[left, tail:], work[left + 1, tail:]
        scale = max(1.0, np.max(np.abs(u)), np.max(np.abs(v)))
        if abs(pivot) < 0.01 * scale:
            break

        prefactor *= pivot
        work[tail:, tail:] += (np.outer(v, u) - np.outer(u, v)) / pivot

    # 主元偏小时，对剩余距离分别计算带选主元的 Pfaffian。
    def wick(left, middle, right):
        indices = np.r_[left, middle, right]
        return pfaffian(matrix[np.ix_(indices, indices)])

    for r_i in range(distance + 1, r.size):
        a_r = 2 * r_i
        middle = np.arange(2, a_r)
        Cab[0, r_i] = wick(1, middle, a_r)
        Cab[4, r_i] = -wick(0, middle, a_r + 1)
        Cab[1, r_i] = Cab[3, r_i] = 0.5j * (
            wick(1, middle, a_r + 1) + wick(0, middle, a_r)
        )

    # 对称关联在周期链上满足 Cab(N-r) = Cab(r)。
    return np.real_if_close(np.concatenate((Cab, Cab[:, -2:0:-1]), axis=1))


def form_factor_weights(N):
    """构造式 (14) 的权重，端点 q=0、pi 单独处理。"""
    m = np.arange(N // 2 + 1)
    q = np.pi * (2 * m / N)
    r = np.arange(N)
    length = N - r
    T = np.empty((q.size, N))

    k = q[1:-1, None]
    T[1:-1] = 0.5 * (
        length * np.cos(k * r) - np.sin(k * r) / np.tan(k)
    )
    T[0] = length
    T[-1] = length * (-1)**r
    T[:, 1:] *= 2

    return q, T.T


def max_qfi(J, gamma, Gamma, alpha, h, N, q_grid, weights):
    """最大化每个 q 的 QFI 矩阵的最大特征值。"""
    Cab = spin_correlations(*momentum_state(J, gamma, Gamma, alpha, h, N))
    F_q = (Cab @ weights).T.reshape(q_grid.size, 3, 3)
    F_q = 0.5 * (F_q + F_q.swapaxes(1, 2).conj())
    largest = np.linalg.eigvalsh(F_q)[:, -1]
    index = np.argmax(largest)
    return largest[index], q_grid[index]


PHASE_NAMES = ("AFM", "PM", "spiral")


class Cell(NamedTuple):
    alpha_lo: float
    alpha_hi: float
    h_lo: float
    h_hi: float
    boundaries: frozenset


def phase_probe(J, gamma, Gamma, N):
    """Use continuous-spectrum probes and the finite-chain occupations."""
    probe_k = np.linspace(0.0, np.pi, 2049)[1:-1]
    probe_cos = np.cos(probe_k)
    probe_sin = np.sin(probe_k)

    @lru_cache(maxsize=None)
    def tags(alpha, h):
        # The endpoint signs distinguish the two gapped sectors.
        gapped = 0 if (J - h) * (-J - h) < 0 else 1

        pairing = np.hypot(J * gamma, Gamma * (1 + alpha))
        drift = abs(Gamma * (1 - alpha))
        energy = np.hypot(J * probe_cos - h, pairing * probe_sin) - drift * probe_sin
        tol = 32 * np.finfo(float).eps * max(1.0, abs(J), abs(h), pairing, drift)
        bulk = 2 if np.any(energy < -tol) else gapped

        _, parity, _, _, _, _, occupied = ground_state_sector(J, gamma, Gamma, alpha, h, N)
        if parity:
            single = [N // 2 - 1, N - 1]
            paired_count = occupied.sum() - occupied[single].sum()
        else:
            paired_count = occupied.sum()
        finite = 2 if paired_count else gapped
        return bulk, finite

    return tags


def adaptive_cells(base_points, refine_level, tags):
    """Subdivide only the axes with numerically detected phase changes."""
    alpha_edges = np.linspace(-1.0, 1.0, base_points)
    h_edges = np.linspace(0.0, 2.0, base_points)
    leaves = []

    def subdivide(a0, a1, h0, h1, a_depth=0, h_depth=0):
        am = (a0 + a1) / 2
        hm = (h0 + h1) / 2
        sample = np.array([
            [tags(a, h) for a in (a0, am, a1)]
            for h in (h0, hm, h1)
        ])
        changes_a = np.any(sample[:, 1:] != sample[:, :-1])
        changes_h = np.any(sample[1:, :] != sample[:-1, :])
        # Straight segments can use extra resolution perpendicular to the boundary.
        extra = 2 if refine_level > 0 else 0
        split_a = changes_a and a_depth < refine_level + (0 if changes_h else extra)
        split_h = changes_h and h_depth < refine_level + (0 if changes_a else extra)

        if not split_a and not split_h:
            boundaries = frozenset(
                pair
                for mode in (0, 1)
                for pair in combinations(sorted(set(sample[:, :, mode].flat)), 2)
            )
            leaves.append(Cell(a0, a1, h0, h1, boundaries))
            return

        a_parts = (a0, am, a1) if split_a else (a0, a1)
        h_parts = (h0, hm, h1) if split_h else (h0, h1)
        for low_h, high_h in zip(h_parts[:-1], h_parts[1:]):
            for low_a, high_a in zip(a_parts[:-1], a_parts[1:]):
                subdivide(
                    low_a, high_a, low_h, high_h,
                    a_depth + int(split_a), h_depth + int(split_h),
                )

    for h0, h1 in zip(h_edges[:-1], h_edges[1:]):
        for a0, a1 in zip(alpha_edges[:-1], alpha_edges[1:]):
            subdivide(a0, a1, h0, h1)
    return leaves



def add_plot_samples(cells):
    """Keep the existing cell centers and add samples inside coarse cells."""
    marked_region = PlotPath([
        (-0.36, 1.08), (-0.34, 1.21), (-0.25, 1.36), (-0.09, 1.50),
        (0.12, 1.57), (0.37, 1.61), (0.59, 1.58), (0.81, 1.50),
        (1.01, 1.41), (1.01, 0.82), (0.86, 0.77), (0.63, 0.78),
        (0.36, 0.82), (0.10, 0.89), (-0.13, 0.96), (-0.30, 1.02),
        (-0.36, 1.08),
    ])

    def edges(low, high, max_step):
        count = max(1, int(np.ceil((high - low) / max_step)))
        if count % 2 == 0:
            count += 1
        return np.linspace(low, high, count + 1)

    samples = []
    for cell in cells:
        center = ((cell.alpha_lo + cell.alpha_hi) / 2, (cell.h_lo + cell.h_hi) / 2)
        max_step = 0.025 if marked_region.contains_point(center) else 0.05
        a_edges = edges(cell.alpha_lo, cell.alpha_hi, max_step)
        h_edges = edges(cell.h_lo, cell.h_hi, max_step)

        if a_edges.size == 2 and h_edges.size == 2:
            samples.append(cell)
            continue

        for h0, h1 in zip(h_edges[:-1], h_edges[1:]):
            for a0, a1 in zip(a_edges[:-1], a_edges[1:]):
                samples.append(Cell(a0, a1, h0, h1, cell.boundaries))

    return samples


def scan_f_max(J, gamma, Gamma, N, grid_size, refine_level, output_dir, exponents, show=False):
    q_grid, weights = form_factor_weights(N)
    cells = adaptive_cells(grid_size, refine_level, phase_probe(J, gamma, Gamma, N))
    boundary_counts = {
        pair: sum(pair in cell.boundaries for cell in cells)
        for pair in combinations(range(len(PHASE_NAMES)), 2)
    }
    print(f"Adaptive cells: {len(cells)} (coarse cells: {(grid_size - 1)**2})")
    for (first, second), count in boundary_counts.items():
        print(f"{PHASE_NAMES[first]} / {PHASE_NAMES[second]}: {count} boundary cells")
    original_count = len(cells)
    cells = add_plot_samples(cells)
    print(f"Plot samples: {len(cells)} ({len(cells) - original_count} added)", flush=True)
    print("", flush=True)

    vertices = [
        [(cell.alpha_lo, cell.h_lo), (cell.alpha_hi, cell.h_lo),
         (cell.alpha_hi, cell.h_hi), (cell.alpha_lo, cell.h_hi)]
        for cell in cells
    ]
    centers = np.array([
        ((cell.alpha_lo + cell.alpha_hi) / 2, (cell.h_lo + cell.h_hi) / 2)
        for cell in cells
    ])
    F_max = np.full(len(cells), np.nan)
    q_max = np.empty_like(F_max)

    fig, ax = plt.subplots(figsize=(8.2, 6.2), layout="constrained")
    manager = fig.canvas.manager
    # Expand both the low values and the AFM-PM crossover in the color scale.
    phase_cmap = LinearSegmentedColormap.from_list(
        "phase_contrast",
        [(0.000, "#142452"), (0.009, "#254E9B"),
         (0.018, "#1381A7"), (0.036, "#209E79"),
         (0.065, "#6FBD57"), (0.120, "#87C061"),
         (0.220, "#9CC953"), (0.270, "#B7D653"),
         (0.315, "#E7D053"), (0.360, "#FFCA66"),
         (0.405, "#FFD299"), (0.480, "#FFDDA7"),
         (1.000, "#FFEFCF")],
        N=2048,
    )
    image = PolyCollection(vertices, cmap=phase_cmap, edgecolors="none")
    image.set_array(np.ma.masked_invalid(F_max))
    ax.add_collection(image)
    fig.colorbar(image, ax=ax, label=r"$F_{\max}$")
    ax.set(xlabel=r"$\alpha$", ylabel=r"$h$", xlim=(-1, 1), ylim=(0, 2))
    ax.set_title(rf"$F_{{\max}}(\alpha,h),\quad N={N}$")
    for point in SAMPLE_POINTS:
        ax.scatter(point.alpha, point.h, color=point.color, marker=point.marker, s=38,
                   edgecolors="white", linewidths=0.9, zorder=6)
    mark_phase_scaling(ax, J, gamma, Gamma, exponents)
    if show:
        plt.show(block=False)

    redrawing_step = max(1, len(cells) // 60)
    progress_step = max(1, len(cells) // 10)
    for i, (alpha, h) in enumerate(centers):
        F_max[i], q_max[i] = max_qfi(J, gamma, Gamma, alpha, h, N, q_grid, weights)

        if show and (i + 1) % redrawing_step == 0:
            image.set_array(np.ma.masked_invalid(F_max))
            image.set_clim(F_max[:i + 1].min(), F_max[:i + 1].max())
            manager.set_window_title(f"F_max(alpha,h) | {i + 1}/{len(cells)}")
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
        if (i + 1) % progress_step == 0:
            print(f"Phase diagram: {i + 1}/{len(cells)}", flush=True)

    image.set_array(F_max)
    image.set_clim(F_max.min(), F_max.max())
    i = np.argmax(F_max)
    print(f"F_max = {F_max[i]:.9f}")
    print(f"alpha = {centers[i, 0]:.6f}, h = {centers[i, 1]:.6f}")
    print(f"q/pi = {q_max[i] / np.pi:.6f}")
    output = output_dir / "F_max_phase_marked.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"Saved figure: {output}", flush=True)
    if show:
        manager.set_window_title("F_max(alpha,h) - adaptive parameter plane")
    return fig


def main():
    parser = argparse.ArgumentParser(description="Calculate the XY-Gamma QFI phase diagram.")
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--N", "--phase-N", type=int, default=100, help="chain size for the phase diagram")
    parser.add_argument("--grid-size", type=int, default=17, help="coarse grid edges on each axis")
    parser.add_argument("--refine-level", type=int, default=7, help="boundary subdivision depth")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fit-table", type=Path, default=DEFAULT_FIT_TABLE,
                        help="CSV of scaling exponents produced by phase_N.py")
    parser.add_argument("--show", action="store_true", help="display the saved phase diagram")
    args = parser.parse_args()

    if args.N < 2 or args.N % 2:
        parser.error("--N 必须是正偶数")
    if args.grid_size < 2:
        parser.error("grid-size 必须至少为 2")

    if args.refine_level < 0:
        parser.error("refine-level must be nonnegative")

    try:
        exponents = read_scaling_exponents(args.fit_table)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"无法读取拟合表 {args.fit_table}: {error}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    phase_fig = scan_f_max(args.J, args.gamma, args.Gamma, args.N, args.grid_size,
                           args.refine_level, args.output_dir, exponents, show=args.show)
    if args.show:
        plt.show()
    plt.close(phase_fig)


if __name__ == "__main__":
    main()
