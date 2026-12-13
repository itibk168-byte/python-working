"""由谱宽归一化 QFI 见证 XY–Gamma 链基态的纠缠深度。

运行 `python entanglement.py` 计算代表性相区和相界，或用 `--input`
读入逐波矢信息。输出由共同轴余弦生成元证实的整数下界及其占 N 的比例。
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"
DEFAULT_SIZES = (64, 128, 256, 512)
SAMPLES = (
    ("A1", "AFM", 0.5, 0.35),
    ("B1", "AFM–chiral", -0.25, 0.25),
    ("B4", "AFM–PM", 0.0625, 1.0),
    ("C1", "Chiral", -0.5, 0.4),
    ("B8", "Chiral–PM", -0.625, np.sqrt(1.54)),
    ("P2", "PM", 0.0, 1.32),
)


@dataclass(frozen=True)
class State:
    sample: str
    region: str
    N: int
    J: float
    gamma: float
    Gamma: float
    alpha: float
    h: float
    q_over_pi: np.ndarray
    normalized_qfi: np.ndarray
    parity: int | str = ""

    def metadata(self):
        return dict(sample=self.sample, region=self.region, N=self.N, J=self.J,
                    gamma_xy=self.gamma, gamma_exchange=self.Gamma, alpha=self.alpha,
                    h=self.h, parity=self.parity)


class DepthWitness:
    """按局域谱宽排序并给出每个波矢的精确 k-可制备界。"""

    def __init__(self, N):
        if N < 2 or N % 2:
            raise ValueError("N 必须为正偶数，且至少为 2")
        self.N = N
        m = np.arange(N // 2 + 1)
        j = np.arange(1, N + 1)
        self.q_over_pi = 2 * m / N
        # 整数相位避免等价波矢因浮点余弦误差产生不同的局域谱宽。
        grid_weights = np.abs(np.cos(2 * np.pi * np.arange(N) / N))
        grid_weights[grid_weights < 8 * np.finfo(float).eps] = 0.0
        absolute_weights = grid_weights[(m[:, None] * j) % N]
        widths = absolute_weights.sum(axis=1)
        sorted_widths = np.sort(absolute_weights, axis=1)[:, ::-1]
        sorted_widths *= (N / widths)[:, None]
        self.prefix = np.pad(np.cumsum(sorted_widths, axis=1), ((0, 0), (1, 0)))
        self.prefix[:, -1] = N

    def bound(self, k, q_index=None):
        if not 1 <= k <= self.N:
            raise ValueError("k 必须属于 [1, N]")
        prefix = self.prefix if q_index is None else self.prefix[q_index]
        endpoints = np.append(np.arange(0, self.N, k), self.N)
        block_widths = np.diff(prefix[..., endpoints], axis=-1)
        return np.sum(block_widths**2, axis=-1)

    def depth(self, q_index, qfi):
        """查找首次未严格违反的界。k-可制备态的集合随 k 扩大。"""
        lo, hi = 0, self.N
        while hi - lo > 1:
            k = (lo + hi) // 2
            threshold = self.bound(k, q_index)
            tolerance = 1e-10 * max(1.0, threshold)
            if qfi > threshold + tolerance:
                lo = k
            else:
                hi = k
        return hi

    def evaluate(self, state):
        if len(state.q_over_pi) != len(self.q_over_pi) or not np.allclose(
            state.q_over_pi, self.q_over_pi, rtol=0, atol=5e-10
        ):
            raise ValueError("数据须覆盖从 0 到 π 的完整环相容波矢集合 q=2πm/N")
        qfi = np.asarray(state.normalized_qfi, dtype=float)
        tolerance = 1e-10 * self.N**2
        if qfi.shape != self.q_over_pi.shape or np.any(~np.isfinite(qfi)) or np.any(
            (qfi < -tolerance) | (qfi > self.N**2 + tolerance)
        ):
            raise ValueError("逐 q 归一化 QFI 必须为有限数，且在 [0,N²] 内")
        qfi = np.clip(qfi, 0.0, self.N**2)
        depth = np.array([self.depth(i, value) for i, value in enumerate(qfi)])
        q_star = int(np.argmax(qfi))
        depth_max = int(depth.max())
        k = max(1, depth_max - 1)
        ratio = qfi / self.bound(k)
        # 先最大化可见证深度，再在同一下界内最大化临界阈值的违反比。
        candidates = np.flatnonzero(depth == depth_max)
        witness = int(candidates[np.argmax(ratio[candidates])])
        summary = {
            **state.metadata(),
            "depth_lower_bound": depth_max,
            "depth_fraction": depth_max / self.N,
            "q_star_over_pi": float(self.q_over_pi[q_star]),
            "F_opt_normalized": float(qfi[q_star]),
            "depth_at_q_star": int(depth[q_star]),
            "depth_at_q_star_fraction": float(depth[q_star] / self.N),
            "q_witness_over_pi": float(self.q_over_pi[witness]),
            "F_at_witness_normalized": float(qfi[witness]),
            "comparison_k": k,
            "R_k_at_q_star": float(ratio[q_star]),
            "R_k_at_witness": float(ratio[witness]),
            "B_k_at_witness_normalized": float(self.bound(k, witness)),
            "B_next_at_witness_normalized": float(self.bound(depth_max, witness)),
        }
        rows = []
        for index, q in enumerate(self.q_over_pi):
            rows.append({
                **state.metadata(), "q_over_pi": float(q),
                "F_opt_normalized": float(qfi[index]),
                "B1_normalized": float(self.bound(1, index)),
                "comparison_k": k, "R_k": float(ratio[index]),
                "depth_lower_bound": int(depth[index]),
                "depth_fraction": float(depth[index] / self.N),
            })
        return summary, rows


def read_spectra(path):
    """读取按样本与尺寸分组的完整 q 谱。各组都须覆盖相同规则的环网格。"""
    groups = {}
    state_fields = ("sample", "region", "N", "J", "gamma_xy", "gamma_exchange", "alpha", "h", "parity")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        table = csv.DictReader(handle)
        fields = set(table.fieldnames or [])
        required = {"N", "q_over_pi", "F_opt_normalized"}
        if not required <= fields:
            raise ValueError(f"输入缺少列：{', '.join(sorted(required - fields))}")
        for row in table:
            row.setdefault("gamma_xy", row.get("gamma", ""))
            row.setdefault("gamma_exchange", row.get("Gamma", ""))
            metadata = tuple(row.get(name, "") for name in state_fields)
            groups.setdefault(metadata, []).append(
                (float(row["q_over_pi"]), float(row["F_opt_normalized"]))
            )
    if not groups:
        raise ValueError("未在输入中找到 q 谱数据")
    for (sample, region, N, J, gamma, Gamma, alpha, h, parity), entries in groups.items():
        q, qfi = np.array(sorted(entries)).T
        yield State(sample or "Input", region, int(N), float(J or 1.0), float(gamma or 0.6),
                    float(Gamma or 0.6), float(alpha or "nan"), float(h or "nan"), q, qfi,
                    int(parity) if parity else "")


def compute_spectra(args):
    from xy_gamma_core import XYGammaQFI

    samples = SAMPLES
    if args.alpha is not None:
        samples = (("Custom", "", args.alpha, args.h),)
    for N in sorted(set(args.sizes)):
        solver = XYGammaQFI(N, J=args.J, gamma=args.gamma, Gamma=args.Gamma)
        for name, region, alpha, h in samples:
            result = solver.spectrum(alpha, h)
            yield State(name, region, N, args.J, args.gamma, args.Gamma, alpha, h,
                        np.asarray(result["q"]) / np.pi, np.asarray(result["normalized"]),
                        int(result["parity"]))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_depth(rows, output):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.7, "legend.frameon": False, "svg.fonttype": "none",
        "pdf.fonttype": 42, "axes.unicode_minus": False,
    })
    colors = ("#24537C", "#61758E", "#875C2D", "#00867B", "#A35062", "#494F53")
    markers = ("o", "s", "^", "D", "v", "P")
    grouped = {}
    for row in rows:
        key = row["sample"], row["region"], row["alpha"], row["h"]
        grouped.setdefault(key, []).append(row)
    fig, (ax_depth, ax_q) = plt.subplots(1, 2, figsize=(7.2, 2.95),
                                        gridspec_kw={"width_ratios": (1.1, 1)})
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.19, top=0.75, wspace=0.36)
    for index, ((name, region, _, _), series) in enumerate(grouped.items()):
        series = sorted(series, key=lambda row: row["N"])
        color = colors[index % len(colors)]
        overlapping_series = name in ("B1", "P2")
        ax_depth.plot([row["N"] for row in series], [row["depth_fraction"] for row in series],
                      marker=markers[index % len(markers)], color=color,
                      mfc="none" if overlapping_series else color,
                      ls="--" if overlapping_series else "-",
                      ms=5 if overlapping_series else 3.8, lw=1.0,
                      label=f"{name}: {region}" if region else name)
    sizes = sorted({row["N"] for row in rows})
    ax_depth.set_xscale("log", base=2)
    ax_depth.set_yscale("log")
    if len(sizes) <= 6:
        ax_depth.set_xticks(sizes)
    ax_depth.xaxis.set_major_formatter(ScalarFormatter())
    observed_fractions = [row["depth_fraction"] for row in rows]
    axis_min = 0.78 * min(min(observed_fractions), max(observed_fractions) / 1.8)
    ax_depth.set_ylim(axis_min, min(1.15, 1.28 * max(observed_fractions)))
    if axis_min >= 0.1:
        ax_depth.set_yticks([value for value in (0.1, 0.2, 0.5, 1.0)
                            if axis_min <= value <= ax_depth.get_ylim()[1]])
        ax_depth.yaxis.set_major_formatter(ScalarFormatter())
    ax_depth.set_xlabel(r"Chain length $N$")
    ax_depth.set_ylabel(r"Certified depth fraction $D_{\rm cert}/N$")
    ax_depth.grid(axis="y", alpha=0.2, linewidth=0.6)
    ax_depth.legend(fontsize=6.6, loc="lower left", bbox_to_anchor=(0.0, 1.025),
                    ncol=3, handlelength=1.15, columnspacing=0.65, borderaxespad=0.0)

    largest = [max(series, key=lambda row: row["N"]) for series in grouped.values()]
    x = np.arange(len(largest))
    displacement = np.rint([(row["q_witness_over_pi"] - row["q_star_over_pi"])
                            * row["N"] / 2 for row in largest]).astype(int)
    ax_q.axhline(0, color="#8E989E", lw=0.7, zorder=1)
    ax_q.vlines(x, 0, displacement, color="#A35062", linewidth=1.05, zorder=2)
    ax_q.scatter(x, displacement, c=np.where(displacement == 0, "#61758E", "#A35062"),
                 marker="o", s=21, zorder=3)
    ax_q.set_xticks(x, [row["sample"] for row in largest])
    ymin = min(0, displacement.min())
    ymax = max(1 if not ymin else 0, displacement.max())
    margin = (ymax - ymin) * 0.18
    ax_q.set_ylim(ymin - margin, ymax + margin)
    ax_q.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_q.set_xlim(-0.45, len(largest) - 0.55)
    ax_q.set_ylabel(r"Wave-vector shift $N(q_{\rm w}-q_\star)/2\pi$")
    label = fr"Representative point at $N={sizes[-1]}$" if len({r['N'] for r in largest}) == 1 else "Representative point at its largest size"
    ax_q.set_xlabel(label)
    ax_q.grid(axis="y", alpha=0.2, linewidth=0.6)
    for label, axis in zip("ab", (ax_depth, ax_q)):
        axis.text(-0.07, 1.115, label, transform=axis.transAxes, fontweight="bold",
                  fontsize=10, va="baseline", ha="right")
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(output / f"entanglement_depth.{suffix}", dpi=450, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="逐 q CSV，列为 N,q_over_pi,F_opt_normalized")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--alpha", type=float, help="指定单个参数点的 α，须同时指定 --h")
    parser.add_argument("--h", type=float, help="指定单个参数点的 h")
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--qstar-comparison", action="store_true", help="同时计算 q_star 与费米点的比较")
    parser.add_argument("--no-plot", action="store_true", help="只写纠缠见证数据表")
    args = parser.parse_args()
    if (args.alpha is None) != (args.h is None):
        parser.error("--alpha 和 --h 必须同时给定")
    if args.input and args.alpha is not None:
        parser.error("--input 与自定义模型参数点不可同时使用")
    if not args.input and args.alpha is None and (args.J, args.gamma, args.Gamma) != (1.0, 0.6, 0.6):
        parser.error("自定义耦合须指定 --alpha 和 --h，默认代表点按固定耦合选取")
    if any(N < 2 or N % 2 for N in args.sizes):
        parser.error("--sizes 须为不小于 2 的偶数")

    spectra = read_spectra(args.input) if args.input else compute_spectra(args)
    summary, per_q = [], []
    witness_by_size = {}
    for state in spectra:
        if state.N not in witness_by_size:
            witness_by_size[state.N] = DepthWitness(state.N)
        result, detail = witness_by_size[state.N].evaluate(state)
        summary.append(result)
        per_q.extend(detail)
        print(f"{state.sample} N={state.N}: D >= {result['depth_lower_bound']}, "
              f"D/N >= {result['depth_fraction']:.6f}, "
              f"D(q_star) >= {result['depth_at_q_star']}", flush=True)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "entanglement_depth.csv", summary)
    write_csv(output / "qfi_spectrum.csv", per_q)
    if not args.no_plot:
        plot_depth(summary, output)
    if args.qstar_comparison:
        from qstar_analysis import run_comparison
        run_comparison(output)


if __name__ == "__main__":
    main()
