"""XY-Gamma 周期链的最优 QFI，生成一张热图和两张参数截线图。

依赖安装
    python -m pip install numpy scipy matplotlib
运行
    python optimal_qfi.py
加密计算
    python optimal_qfi.py --grid-points 241 --cut-points 1201 --q-points 2049
重新绘制已有结果
    python optimal_qfi.py --plot-only

约定
    H = sum_j [J(1+gamma)/2 X_j X_(j+1)
               + J(1-gamma)/2 Y_j Y_(j+1)
               + Gamma (X_j Y_(j+1) + alpha Y_j X_(j+1)) + h Z_j]
    S_q(n) = (1/2) sum_(j=1)^N cos(q*j) n.sigma_j,  |n| = 1
    F_opt(alpha,h) = max_(0<=q<=pi) max_(|n|=1) 4 Var(S_q(n))

采用有限偶数 N 的周期自旋链。比较两个物理宇称扇区，选取能量较低的
纯宇称基态；能量在浮点误差内相等时选偶宇称态。严格零能模的占据约定
由 sector() 固定。所有曲线均保留余弦的原始幅度。q 连续优化，n 由 QFI
矩阵的最大本征值精确优化。全局 q 搜索采用网格定位全部候选峰后逐峰细化。
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# 子进程各用一个 BLAS 线程，避免多进程和矩阵库同时争用 CPU。
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import minimize_scalar


J = 1.0
GAMMA_XY = 0.6
GAMMA = 0.6
ALPHA_FIXED = -0.5
H_FIXED = 0.4
FIELDS = (
    "F_opt", "q_star_over_pi", "n_x", "n_y", "n_z",
    "parity", "energy", "sector_gap",
)


def pfaffian(matrix):
    """用带选主元的反对称消元计算 Pfaffian，保留复数收缩。"""
    work = np.array(matrix, dtype=complex, copy=True)
    result = 1.0 + 0.0j
    for start in range(0, len(work), 2):
        pivot_column = start + 1 + np.argmax(np.abs(work[start, start + 1:]))
        if abs(work[start, pivot_column]) < 1e-14:
            return 0.0j
        if pivot_column != start + 1:
            work[[start + 1, pivot_column], :] = work[[pivot_column, start + 1], :]
            work[:, [start + 1, pivot_column]] = work[:, [pivot_column, start + 1]]
            result = -result
        pivot = work[start, start + 1]
        result *= pivot
        first = work[start, start + 2:].copy()
        second = work[start + 1, start + 2:].copy()
        work[start + 2:, start + 2:] += (
            np.outer(second, first) - np.outer(first, second)
        ) / pivot
    return result


def maximum_eigenvalue(components):
    """四个分量按 xx, yy, xy, zz 排列，利用宇称消去 xz 和 yz。"""
    xx, yy, xy, zz = np.moveaxis(np.asarray(components), -1, 0)
    transverse = (xx + yy + np.hypot(xx - yy, 2 * xy)) / 2
    return np.maximum(transverse, zz)


class XYGammaQFI:
    """缓存 Fourier 和空间权重，逐点计算基态关联与最优 QFI。"""

    def __init__(self, N=32, q_points=1025):
        if N < 4 or N % 2:
            raise ValueError("N 必须是大于等于 4 的偶数。")
        if q_points < 16 * N + 1:
            raise ValueError("为充分分辨有限环探针峰，q_points 至少取 16*N+1。")
        self.N = N
        self.q_grid = np.linspace(0, np.pi, q_points)
        self.harmonics = np.arange(2 * N + 1)
        self.cosine_grid = np.cos(np.outer(self.q_grid, self.harmonics))
        self.offset = N - 1
        self.prepared = {}
        distances = np.arange(-N + 1, N)
        for parity in (1, -1):
            shift = 0.5 if parity == 1 else 0.0
            k = 2 * np.pi * (np.arange(N) - N // 2 + shift) / N
            special = np.isclose(np.sin(k), 0) if parity == -1 else np.zeros(N, bool)
            partner = np.argmin(
                abs(np.exp(1j * k[:, None]) - np.exp(-1j * k[None, :])), axis=1
            )
            fourier = np.exp(1j * np.outer(distances, k)) / N
            self.prepared[parity] = dict(
                k=k, special=special, partner=partner, fourier=fourier
            )

        side = N // 2 + 1
        self.displacements = np.arange(side)[None, :] - np.arange(side)[:, None]
        self.delta = np.eye(side)
        self.strings = []
        for distance in range(1, N // 2 + 1):
            middle = list(range(2, 2 * distance))
            self.strings.append((
                np.arange(1, 2 * distance + 1),
                np.array([0] + middle + [2 * distance + 1]),
                np.array([1] + middle + [2 * distance + 1]),
                np.array([0] + middle + [2 * distance]),
            ))

        sites = np.arange(1, N + 1)
        self.absolute_distance = abs(sites[:, None] - sites[None, :]).ravel()
        self.site_sum = (sites[:, None] + sites[None, :]).ravel()
        self.cyclic_distance = (sites[None, :] - sites[:, None]) % N

    def sector(self, alpha, h, parity):
        """JW + Bogoliubov，填充负能模，再施加扇区的物理宇称约束。"""
        prepared = self.prepared[parity]
        k = prepared["k"]
        a = J * GAMMA_XY
        g = GAMMA * (1 + alpha)
        d = GAMMA * (1 - alpha)
        xi = J * np.cos(k) - h
        amplitude = np.sqrt(xi**2 + (a**2 + g**2) * np.sin(k)**2)
        epsilon = 2 * amplitude + 2 * d * np.sin(k)
        special = prepared["special"]
        # PBC 费米子扇区的 k=0,pi 是独立的物理费米子模。
        epsilon[special] = 2 * xi[special]
        occupied = (epsilon < 0).astype(int)
        if (-1) ** int(occupied.sum()) != parity:
            index = np.argmin(abs(epsilon))
            occupied[index] = 1 - occupied[index]
        energy = float(np.dot(epsilon, occupied - 0.5))

        paired = ~special
        if np.any(amplitude[paired] < 1e-13):
            raise ValueError("成对 BdG 块出现简并，需要指定该简并基态。")
        opposite = occupied[prepared["partner"]]
        R = 1 - occupied - opposite
        D = occupied - opposite
        nc = np.zeros(self.N)
        pc = np.zeros(self.N, dtype=complex)
        nc[paired] = (1 + D[paired] - R[paired] * xi[paired] / amplitude[paired]) / 2
        pc[paired] = (
            R[paired] * (-g + 1j * a) * np.sin(k[paired]) / (2 * amplitude[paired])
        )
        nc[special] = occupied[special]
        return energy, nc, pc

    def correlations(self, alpha, h):
        """完整 JW 字符串经 Wick–Pfaffian 求出 xx, yy, 对称 xy, 连接 zz。"""
        even = self.sector(alpha, h, 1)
        odd = self.sector(alpha, h, -1)
        tolerance = 128 * np.finfo(float).eps * max(1, abs(even[0]), abs(odd[0]))
        parity = 1 if even[0] <= odd[0] + tolerance else -1
        energy, nc, pc = even if parity == 1 else odd
        fourier = self.prepared[parity]["fourier"]
        G = fourier @ nc
        P = fourier.conj() @ pc
        gp = G[self.offset + self.displacements]
        gm = G[self.offset - self.displacements]
        pair = P[self.offset + self.displacements]

        contractions = np.empty((self.N + 2, self.N + 2), dtype=complex)
        contractions[0::2, 0::2] = self.delta + gp - gm + pair - pair.conj()
        contractions[1::2, 1::2] = -self.delta - gp + gm + pair - pair.conj()
        contractions[0::2, 1::2] = self.delta - gp - gm - pair - pair.conj()
        contractions[1::2, 0::2] = -self.delta + gp + gm - pair - pair.conj()
        upper = np.triu(contractions, 1)
        contractions = upper - upper.T

        corr = np.zeros((self.N, 4))
        corr[0, :2] = 1
        mz = float((1 - 2 * G[self.offset]).real)
        corr[:, 3] = 4 * (abs(P[self.offset:])**2 - abs(G[self.offset:])**2)
        corr[0, 3] = 1 - mz**2
        for distance, strings in enumerate(self.strings, 1):
            values = np.array([
                factor * pfaffian(contractions[np.ix_(indices, indices)])
                for factor, indices in zip((1, -1, 1j, 1j), strings)
            ])
            if np.max(abs(values.imag)) > 1e-8:
                raise ArithmeticError("横向自旋关联出现非零虚部。")
            xx, yy, xy, yx = values.real
            corr[distance, :3] = (xx, yy, (xy + yx) / 2)
            corr[self.N - distance, :3] = corr[distance, :3]
        return corr, parity, energy, abs(even[0] - odd[0])

    def coefficients(self, corr):
        """K(q)=sum_m A_m cos(mq)，精确保留任意连续 q 的有限环权重。"""
        kernel = corr[self.cyclic_distance]
        coefficients = np.empty((2 * self.N + 1, 4))
        for component in range(4):
            weights = 0.5 * kernel[..., component].ravel()
            coefficients[:, component] = (
                np.bincount(self.absolute_distance, weights, minlength=2 * self.N + 1)
                + np.bincount(self.site_sum, weights, minlength=2 * self.N + 1)
            )
        return coefficients

    def components(self, q, coefficients):
        return np.cos(np.asarray(q)[..., None] * self.harmonics) @ coefficients

    def optimize_q(self, coefficients):
        """在 q 网格中定位所有候选峰，并逐一进行有界连续优化。"""
        values = maximum_eigenvalue(self.cosine_grid @ coefficients)
        peaks = np.flatnonzero(
            (values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])
            & ((values[1:-1] > values[:-2]) | (values[1:-1] > values[2:]))
        ) + 1
        candidates = [(float(values[0]), 0.0), (float(values[-1]), np.pi)]
        intervals = [(self.q_grid[i - 1], self.q_grid[i + 1]) for i in peaks]
        intervals += [(self.q_grid[0], self.q_grid[1]),
                      (self.q_grid[-2], self.q_grid[-1])]
        for lower, upper in intervals:
            result = minimize_scalar(
                lambda q: -float(maximum_eigenvalue(self.components(q, coefficients))),
                bounds=(lower, upper), method="bounded",
                options={"xatol": 1e-11, "maxiter": 100},
            )
            candidates.append((-float(result.fun), float(result.x)))
        best = max(candidates)
        endpoint = max(candidates[:2])
        return endpoint if endpoint[0] >= best[0] - 1e-8 else best

    def evaluate(self, alpha, h):
        """输出最大 QFI、最优 q/π、最优方向及所选基态的信息。"""
        corr, parity, energy, gap = self.correlations(alpha, h)
        coefficients = self.coefficients(corr)
        maximum, q_star = self.optimize_q(coefficients)
        xx, yy, xy, zz = self.components(q_star, coefficients)
        matrix = np.array([[xx, xy, 0], [xy, yy, 0], [0, 0, zz]])
        _, vectors = np.linalg.eigh(matrix)
        direction = vectors[:, -1]
        if direction[np.argmax(abs(direction))] < 0:
            direction = -direction
        return np.array([maximum, q_star / np.pi, *direction, parity, energy, gap])


_calculator = None


def initialize_worker(N, q_points):
    global _calculator
    _calculator = XYGammaQFI(N, q_points)


def evaluate_column(index, alpha, hs):
    return index, np.array([_calculator.evaluate(alpha, h) for h in hs])


def compute_data(N, grid_points, cut_points, q_points, workers):
    """热图和两条独立加密截线；每一点都重新选择基态并优化探针。"""
    alphas = np.linspace(-1, 1, grid_points)
    hs = np.linspace(0, 2, grid_points)
    cut_h = np.linspace(0, 2, cut_points)
    cut_alpha = np.linspace(-1, 1, cut_points)
    grid = np.empty((grid_points, grid_points, len(FIELDS)))
    cut_vs_h = np.empty((cut_points, len(FIELDS)))
    cut_vs_alpha = np.empty((cut_points, len(FIELDS)))
    jobs = [(i, a, hs) for i, a in enumerate(alphas)]
    jobs.append((grid_points, ALPHA_FIXED, cut_h))
    jobs += [(grid_points + 1 + i, a, np.array([H_FIXED]))
             for i, a in enumerate(cut_alpha)]
    start = time.perf_counter()

    def store(index, values):
        if index < grid_points:
            grid[:, index] = values
        elif index == grid_points:
            cut_vs_h[:] = values
        else:
            cut_vs_alpha[index - grid_points - 1] = values[0]

    def progress(done):
        if done % 20 == 0 or done == len(jobs):
            print(f"{done}/{len(jobs)} tasks, {time.perf_counter() - start:.1f} s",
                  flush=True)

    if workers == 1:
        initialize_worker(N, q_points)
        for done, job in enumerate(jobs, 1):
            store(*evaluate_column(*job))
            progress(done)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                                 initargs=(N, q_points)) as pool:
            pending = [pool.submit(evaluate_column, *job) for job in jobs]
            for done, future in enumerate(as_completed(pending), 1):
                store(*future.result())
                progress(done)
    return dict(
        alpha=alphas, h=hs, grid=grid, cut_h=cut_h, cut_vs_h=cut_vs_h,
        cut_alpha=cut_alpha, cut_vs_alpha=cut_vs_alpha, N=np.array(N),
        q_points=np.array(q_points), J=np.array(J), gamma=np.array(GAMMA_XY),
        Gamma=np.array(GAMMA), alpha_fixed=np.array(ALPHA_FIXED),
        h_fixed=np.array(H_FIXED), fields=np.array(FIELDS),
        runtime_seconds=np.array(time.perf_counter() - start),
    )


def save_csv(data, output):
    """源数据中保留最优波矢与方向，方便检查切线上的分支切换。"""
    with (output / "optimal_qfi_alpha_h.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("alpha", "h", *FIELDS))
        for j, h in enumerate(data["h"]):
            for i, alpha in enumerate(data["alpha"]):
                writer.writerow((alpha, h, *data["grid"][j, i]))
    for filename, axis, values, fixed, varying_h in (
        ("optimal_qfi_vs_h.csv", data["cut_h"], data["cut_vs_h"],
         float(data["alpha_fixed"]), True),
        ("optimal_qfi_vs_alpha.csv", data["cut_alpha"], data["cut_vs_alpha"],
         float(data["h_fixed"]), False),
    ):
        with (output / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("alpha", "h", *FIELDS))
            for position, result in zip(axis, values):
                alpha, h = (fixed, position) if varying_h else (position, fixed)
                writer.writerow((alpha, h, *result))


def plot_results(data, output, show=False):
    """生成用户指定的三张图，使用原始 F_Q 而非密度 F_Q/N。"""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "svg.fonttype": "none", "pdf.fonttype": 42,
        "legend.frameon": False,
    })
    N = int(data["N"])
    subtitle = (
        rf"$J={float(data['J']):g},\ "
        rf"\gamma={float(data['gamma']):g},\ \Gamma={float(data['Gamma']):g},\ N={N}$"
    )

    def export(fig, name):
        fig.savefig(output / f"{name}.png", dpi=450, facecolor="white")

    fig, ax = plt.subplots(figsize=(4.8, 3.8), layout="constrained")
    mesh = ax.pcolormesh(data["alpha"], data["h"], data["grid"][..., 0],
                         shading="nearest", cmap="cividis", vmin=0, vmax=N**2,
                         rasterized=True)
    fig.colorbar(mesh, ax=ax, label=r"$F_Q^{\mathrm{opt}}$")
    ax.set(xlabel=r"$\alpha$", ylabel=r"$h$", xlim=(-1, 1), ylim=(0, 2),
           title="Optimized QFI\n" + subtitle)
    ax.set_xticks((-1, -0.5, 0, 0.5, 1))
    ax.set_yticks((0, 0.5, 1, 1.5, 2))
    export(fig, "01_optimal_qfi_alpha_h")

    for name, positions, values, x_label, fixed_label in (
        ("02_optimal_qfi_vs_h", data["cut_h"], data["cut_vs_h"], r"$h$",
         rf"$\alpha={float(data['alpha_fixed']):g}$"),
        ("03_optimal_qfi_vs_alpha", data["cut_alpha"], data["cut_vs_alpha"],
         r"$\alpha$", rf"$h={float(data['h_fixed']):g}$"),
    ):
        fig, ax = plt.subplots(figsize=(4.8, 3.5), layout="constrained")
        ax.plot(positions, values[:, 0], color="#00647D", linewidth=1.5)
        ax.set(xlabel=x_label, ylabel=r"$F_Q^{\mathrm{opt}}$",
               xlim=(positions[0], positions[-1]),
               ylim=(0, max(1, 1.08 * np.max(values[:, 0]))),
               title="Optimized QFI, " + fixed_label + "\n" + subtitle)
        ax.grid(axis="y", color="#E5E9EB", linewidth=0.6)
        ax.set_axisbelow(True)
        export(fig, name)
    if show:
        plt.show()
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--N", type=int, default=128, help="周期链的偶数格点数")
    parser.add_argument("--grid-points", type=int, default=41, help="热图每个参数的点数")
    parser.add_argument("--cut-points", type=int, default=201, help="每条截线的点数")
    parser.add_argument("--q-points", type=int, default=4097, help="连续 q 优化的初始网格")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--plot-only", action="store_true", help="读取输出目录已有 NPZ 重画")
    parser.add_argument("--show", action="store_true", help="保存后显示三个绘图窗口")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "optimal_qfi_data.npz"
    if args.plot_only:
        with np.load(archive, allow_pickle=False) as saved:
            data = dict(saved)
    else:
        if min(args.grid_points, args.cut_points) < 2 or args.workers < 1:
            parser.error("扫描点数至少为 2，workers 至少为 1。")
        XYGammaQFI(args.N, args.q_points)
        data = compute_data(args.N, args.grid_points, args.cut_points,
                            args.q_points, args.workers)
        np.savez_compressed(archive, **data)
        save_csv(data, args.output)
    plot_results(data, args.output, show=args.show)
    print(f"Saved three figures and source data to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
