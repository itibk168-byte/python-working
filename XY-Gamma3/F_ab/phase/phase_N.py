"""Fit log-log QFI scaling at seven XY-Gamma sample points."""

import argparse
import csv
from math import sqrt
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np




class SamplePoint(NamedTuple):
    h: float
    alpha: float
    h_label: str
    phase_name: str
    color: str
    marker: str


SAMPLE_POINTS = (
    SamplePoint(0.4, -0.5, "0.4", "Spiral", "#0072B2", "o"),
    SamplePoint(0.4, 0.5, "0.4", "AFM", "#D55E00", "s"),
    SamplePoint(1.4, 0.5, "1.4", "PM", "#009E73", "^"),
    SamplePoint(0.4, -0.25, "0.4", "AFM-Spiral", "#8F3B76", "D"),
    SamplePoint(1.0, 0.5, "1", "AFM-PM", "#B37805", "v"),
    SamplePoint(sqrt(1.36), -0.5, "sqrt(1.36)", "Spiral-PM", "#4A589A", "P"),
    SamplePoint(1.0, -0.25, "1", "AFM-PM-Spiral", "#8C564B", "X"),
)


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


def real_pfaffian(work):
    """用带选主元的消元计算实反对称矩阵的 Pfaffian。"""
    result = 1.0
    for i in range(0, len(work), 2):
        j = i + 1 + np.argmax(np.abs(work[i, i + 1:]))
        pivot = work[i, j]
        if pivot == 0:
            return 0.0
        if j != i + 1:
            work[[i + 1, j]] = work[[j, i + 1]]
            work[:, [i + 1, j]] = work[:, [j, i + 1]]
            result = -result
        result *= pivot
        u = work[i, i + 2:] / pivot
        v = work[i + 1, i + 2:]
        work[i + 2:, i + 2:] += np.outer(v, u) - np.outer(u, v)
    return result


def spin_correlations(n_k, p_k, k):
    """返回 Cab，行顺序为 xx, xy, xz, yx, yy, yz, zx, zy, zz。"""
    N = len(k)
    r = np.arange(N // 2 + 1)
    G = np.exp(1j * k[0] * r) * np.fft.ifft(n_k)[:r.size]
    P = np.exp(-1j * k[0] * r) * np.fft.fft(p_k)[:r.size] / N
    mz = 1 - 2 * np.mean(n_k)

    # 用 -i D M D 将 Wick 矩阵 M 化为实反对称矩阵，D 在 B 算符上取 i。
    contractions = 2 * np.stack(((G + P).imag, -(G + P).real,
                                 (G - P).real, (G - P).imag), axis=1).reshape(r.size, 2, 2)
    contractions[0] = [[0, mz], [-mz, 0]]
    size = 2 * r.size
    order = np.arange(size)
    positions = order.copy()
    sites, kinds = order // 2, order % 2
    work = np.zeros((size, size))
    for i in range(size - 1):
        work[i, i + 1:] = contractions[sites[i + 1:] - sites[i], kinds[i], kinds[i + 1:]]
        work[i + 1:, i] = -work[i, i + 1:]

    Cab = np.zeros((9, r.size))
    Cab[:, 0] = [1, 0, 0, 0, 1, 0, 0, 0, 1 - mz**2]
    Cab[8, 1:] = 4 * (np.abs(P[1:])**2 - np.abs(G[1:])**2)

    block_size = 24
    updates_u = np.empty((block_size, size))
    updates_v = np.empty_like(updates_u)
    updates = 0

    def schur_block(rows, cols):
        if isinstance(cols, slice):
            result = work[rows, cols]
        else:
            result = work[np.ix_(rows, cols)]
        if updates:
            u, v = updates_u[:updates], updates_v[:updates]
            result += v[:, rows].T @ u[:, cols] - u[:, rows].T @ v[:, cols]
        return result

    def move_variable(label, dest):
        source = positions[label]
        if source != dest:
            displaced = order[dest]
            work[[dest, source]] = work[[source, dest]]
            work[:, [dest, source]] = work[:, [source, dest]]
            updates_u[:updates, [dest, source]] = updates_u[:updates, [source, dest]]
            updates_v[:updates, [dest, source]] = updates_v[:updates, [source, dest]]
            order[dest], order[source] = label, displaced
            positions[label], positions[displaced] = dest, source

    pending = []
    prefactor = 1.0
    head = 0
    for distance in range(1, r.size):
        a_r = 2 * distance
        if distance > 1:
            pending.extend((a_r - 2, a_r - 1))
        while pending:
            pos = positions[pending]
            pending_block = schur_block(pos, pos)
            candidates = np.triu(np.abs(pending_block), k=1)
            i, j = np.unravel_index(candidates.argmax(), candidates.shape)
            pivot = pending_block[i, j]
            scale = max(1.0, np.max(np.abs(schur_block(pos[[i, j]], slice(head, None)))))
            # 暂留主元偏小的内部算符，和当前端点一起求 Pfaffian。
            if abs(pivot) < 0.1 * scale:
                break
            # 把第 i、j 个待消元算符移到开头需要 i+j-1 次交换。
            prefactor *= pivot * (-1 if (i + j) % 2 == 0 else 1)
            label_j, label_i = pending.pop(j), pending.pop(i)
            move_variable(label_i, head)
            move_variable(label_j, head + 1)
            tail = slice(head + 2, None)
            u, v = schur_block(np.arange(head, head + 2), tail)
            head += 2
            updates_u[updates, tail] = u / pivot
            updates_v[updates, tail] = v
            updates += 1
            if updates == block_size:
                # 合并秩二更新，并按行写回以限制临时内存占用。
                correction = updates_v[:, tail].T @ updates_u[:, tail]
                for start in range(0, size - head, 256):
                    stop = min(start + 256, size - head)
                    work[head + start:head + stop, tail] += (
                        correction[start:stop] - correction[:, start:stop].T
                    )
                del correction
                updates = 0

        if not pending:
            xx, xy1, xy2, yy = schur_block(positions[[1, 0]], positions[[a_r, a_r + 1]]).ravel()
        else:
            interior = positions[pending]

            def border_pfaffian(left, right):
                indices = np.r_[interior, positions[[left, right]]]
                return real_pfaffian(schur_block(indices, indices))

            xx = border_pfaffian(1, a_r)
            yy = border_pfaffian(0, a_r + 1)
            xy1 = border_pfaffian(1, a_r + 1)
            xy2 = border_pfaffian(0, a_r)
        Cab[0, distance] = prefactor * xx
        Cab[4, distance] = -prefactor * yy
        Cab[1, distance] = Cab[3, distance] = 0.5 * prefactor * (xy1 - xy2)

    return np.concatenate((Cab, Cab[:, -2:0:-1]), axis=1)


def max_qfi(J, gamma, Gamma, alpha, h, N):
    """最大化每个 q 的 QFI 矩阵的最大特征值。"""
    Cab = spin_correlations(*momentum_state(J, gamma, Gamma, alpha, h, N))
    # 合并 r 与 N-r 可消去权重的正弦项，端点 q=0、π 的权重是两倍。
    F_q = (np.fft.rfft(Cab, axis=1).real.T * (N / 2)).reshape(N // 2 + 1, 3, 3)
    F_q[[0, -1]] *= 2
    largest = np.linalg.eigvalsh(F_q)[:, -1]
    index = np.argmax(largest)
    return largest[index], 2 * np.pi * index / N


def scan_scaling(J, gamma, Gamma, sizes):
    """计算七个点用于拟合的 ln(F_Q^max)。"""
    log_qfi = np.empty((len(sizes), len(SAMPLE_POINTS)))
    for row, N in enumerate(sizes):
        started = perf_counter()
        for col, point in enumerate(SAMPLE_POINTS):
            value, _ = max_qfi(J, gamma, Gamma, point.alpha, point.h, N)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"P{col + 1}, N={N}: invalid F_Q^max={value}")
            log_qfi[row, col] = np.log(value)
        print(f"Seven-point scan: N={N}, {perf_counter() - started:.2f} s", flush=True)

    return log_qfi


def save_scaling_fits(sizes, log_qfi, output_dir):
    """对每个参数点做等权线性最小二乘拟合，保存系数表和七张图。"""
    log_sizes = np.log(sizes)
    design = np.column_stack((log_sizes, np.ones_like(log_sizes)))
    coefficients, _, _, _ = np.linalg.lstsq(design, log_qfi, rcond=None)
    slopes, intercepts = coefficients
    fitted = design @ coefficients
    rmse = np.sqrt(np.mean((log_qfi - fitted)**2, axis=0))

    table = output_dir / "seven_point_qfi_fit.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["point", "phase", "h", "alpha", "a", "c", "rmse_lnF"])
        for i, point in enumerate(SAMPLE_POINTS):
            writer.writerow([i + 1, point.phase_name, point.h_label, point.alpha,
                             f"{slopes[i]:.12g}", f"{intercepts[i]:.12g}", f"{rmse[i]:.12g}"])
    print(f"Saved fit table: {table}", flush=True)

    figures = []
    for i, point in enumerate(SAMPLE_POINTS):
        fig, ax = plt.subplots(figsize=(6.8, 4.6), layout="constrained")
        equation = rf"Fit: ${slopes[i]:.6f}\ln N {intercepts[i]:+.6f}$"
        fit_line, = ax.plot(log_sizes, fitted[:, i], "--", color="#263246", linewidth=1.5,
                            label=equation)
        values, = ax.plot(log_sizes, log_qfi[:, i], linestyle="none", color=point.color,
                          marker=point.marker, markersize=4.8, markerfacecolor="white",
                          markeredgewidth=1.2, label=r"Calculated $\ln F_Q^{\max}$")
        h = r"\sqrt{1.36}" if point.h_label == "sqrt(1.36)" else point.h_label
        ax.set(xlabel=r"$\ln N$", ylabel=r"$\ln F_Q^{\max}$",
               title=rf"{point.phase_name}   $(h,\alpha)=({h},{point.alpha:g})$")
        ax.grid(alpha=0.22, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(handles=[values, fit_line], loc="upper left", frameon=False)
        output = output_dir / f"qfi_fit_{i + 1:02d}_{point.phase_name.lower()}.png"
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Saved figure: {output}", flush=True)
        figures.append(fig)
    return figures


def uniform_sizes(max_size, step=None):
    """取恰好结束于 max_size、且间距一致的偶数链长。"""
    minimum = 20 if max_size > 20 else 2
    span = max_size - minimum
    if step is None:
        step = min(span, 10)
    if step < 2 or step % 2 or step > span:
        raise ValueError(f"--step 必须是 2 到 {span} 之间的偶数")
    first = max_size - (span // step) * step
    return list(range(first, max_size + 1, step))


def main():
    parser = argparse.ArgumentParser(description="Fit QFI scaling at seven XY-Gamma sample points.")
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--N", type=int, default=300, help="last even chain size in the scan")
    parser.add_argument("--step", type=int, help="even spacing between sampled sizes (default: 10 for N=300)")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--show", action="store_true", help="display the seven fit plots")
    args = parser.parse_args()

    if args.N < 4 or args.N % 2:
        parser.error("--N 必须是大于或等于 4 的偶数，拟合至少需要两个链长")
    try:
        sizes = uniform_sizes(args.N, args.step)
    except ValueError as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_qfi = scan_scaling(args.J, args.gamma, args.Gamma, sizes)
    figures = save_scaling_fits(sizes, log_qfi, args.output_dir)
    if args.show:
        plt.show()
    for fig in figures:
        plt.close(fig)


if __name__ == "__main__":
    main()
