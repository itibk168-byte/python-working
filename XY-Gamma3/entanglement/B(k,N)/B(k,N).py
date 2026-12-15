"""Plot the XY-Gamma ground-state QFI against weighted entanglement bounds."""

import argparse
from pathlib import Path
from runpy import run_path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator


DEFAULT_MODEL = Path(r"D:\python-code\python-working\XY-Gamma3\F_ab\QFIM\Fab_max.py")
DEFAULT_OUTPUT = (
    Path(r"D:\python-code\python-working\XY-Gamma3\entanglement\B(k,N)")
    / "qfi_entanglement_depth.png"
)


def weighted_bounds(q, N):
    sites = np.arange(1, N + 1)
    widths = np.sort(np.abs(np.cos(q[:, None] * sites)), axis=1)[:, ::-1]
    bounds = np.empty((N, q.size))
    for k in range(1, N + 1):
        groups = np.add.reduceat(widths, np.arange(0, N, k), axis=1)
        bounds[k - 1] = np.sum(groups**2, axis=1)
    return bounds


def ground_state_qfi(model, q, J, gamma, Gamma, alpha, h, N):
    pair, _, _, k, _, f_k, _ = model["f"](J, gamma, Gamma, alpha, h, N)
    xi = J * np.cos(k) - h
    delta = (-Gamma * (1 + alpha) + 1j * J * gamma) * np.sin(k)
    energy = np.hypot(xi, np.abs(delta))
    xi_ratio = np.divide(xi, energy, out=np.ones_like(xi), where=energy > 0)
    u_k = np.sqrt((1 + xi_ratio) / 2)
    v_k = np.exp(1j * np.angle(delta)) * np.sqrt((1 - xi_ratio) / 2)
    if pair == "odd":
        unpaired = [N // 2 - 1, N - 1]
        u_k[unpaired] = 1
        v_k[unpaired] = 0

    n_k, p_k = model["nk"](f_k, u_k, v_k, pair)
    correlations = np.asarray(model["spin_correlations"](n_k, p_k, k))
    matrices = model["form_factors"](correlations, q).T.reshape(q.size, 3, 3)
    matrices = (matrices + matrices.swapaxes(1, 2).conj()) / 2
    # For the pure ground state, the factor of 4 in QFI cancels (1/2)^2 in S_q.
    return np.linalg.eigvalsh(matrices)[:, -1]


def plot_depth(q, qfi, bounds, args):
    # Treat round-off at equality as saturation of the bound.
    depth = 1 + np.count_nonzero(qfi[None, :] > bounds + 1e-9, axis=0)
    line_count = min(args.N - 1, max(3, int(depth.max()) - 1))
    limits = bounds[:line_count]
    ceiling = 1.10 * max(qfi.max(), np.median(limits[-1]), limits[0].max())
    scaled_q = q / np.pi

    palette = LinearSegmentedColormap.from_list(
        "depth", ["#e0f1f5", "#d3e8c6", "#f1edaa", "#f9d892", "#eeaa78", "#de8984"]
    )
    colors = palette(np.linspace(0, 1, line_count + 1))
    edges = [np.zeros_like(q), *np.minimum(limits, ceiling), np.full_like(q, ceiling)]

    fig, ax = plt.subplots(figsize=(10.9, 6.0))
    fig.subplots_adjust(left=0.10, right=0.76, bottom=0.12, top=0.82)
    for lower, upper, color in zip(edges, edges[1:], colors):
        ax.fill_between(scaled_q, lower, upper, color=color, linewidth=0)
    for bound in limits:
        ax.plot(scaled_q, bound, color="#6d6854", linewidth=0.65, alpha=0.85)

    ax.plot(scaled_q, qfi, color="#17212c", linewidth=1.9, zorder=5)
    peak = np.argmax(qfi)
    ax.scatter(scaled_q[peak], qfi[peak], s=29, c="#17212c",
               edgecolors="white", linewidths=0.8, zorder=6)
    ax.set(xlim=(0, 1), ylim=(0, ceiling), xlabel=r"$q/\pi$", ylabel=r"$F_Q^{\max}(q)$")
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(axis="x", linestyle=(0, (2, 4)), color="#425769", linewidth=0.7, alpha=0.45)
    ax.tick_params(which="major", direction="out", length=4, labelsize=10, colors="#263746")
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    for spine in ax.spines.values():
        spine.set_color("#526171")

    fig.text(0.10, 0.937, "Weighted QFI and entanglement depth",
             fontsize=20, weight="semibold", color="#17212c")
    parameters = (rf"XY–Gamma ground state  ·  $N={args.N}$  ·  $J={args.J:g}$, "
                  rf"$\gamma={args.gamma:g}$, $\Gamma={args.Gamma:g}$, "
                  rf"$\alpha={args.alpha:g}$, $h={args.h:g}$")
    fig.text(0.10, 0.885, parameters, fontsize=10, color="#475769")

    handles = [
        Line2D([], [], color="#17212c", linewidth=1.9, label=r"$F_Q^{\max}(q)$"),
        Line2D([], [], color="#6d6854", linewidth=0.8, label=r"Bounds $B(k,N)$"),
    ]
    legend_levels = np.linspace(line_count + 1, 2, min(line_count, 10), dtype=int)
    handles.extend(
        Patch(facecolor=colors[level - 1], label=rf"Depth $\geq {level}$")
        for level in legend_levels
    )
    handles.append(Patch(facecolor=colors[0], label="Not certified"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.035, 1), frameon=False,
              borderaxespad=0, fontsize=9.2, labelspacing=0.56,
              handlelength=1.4, handletextpad=0.6)
    fig.savefig(args.output, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"Peak QFI = {qfi[peak]:.3f} at q/pi = {scaled_q[peak]:.5f}")
    print(f"Largest certified depth on the grid = {depth.max()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=100)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=-0.5)
    parser.add_argument("--h", type=float, default=0.4)
    parser.add_argument("--model-script", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.N < 2 or args.N % 2:
        parser.error("--N must be a positive even integer of at least 2")
    if not args.model_script.is_file():
        parser.error(f"cannot find the XY-Gamma model script at {args.model_script}")

    q = np.linspace(0, np.pi, 2401)
    model = run_path(str(args.model_script))
    qfi = ground_state_qfi(model, q, args.J, args.gamma, args.Gamma, args.alpha, args.h, args.N)
    plot_depth(q, qfi, weighted_bounds(q, args.N), args)


if __name__ == "__main__":
    main()
