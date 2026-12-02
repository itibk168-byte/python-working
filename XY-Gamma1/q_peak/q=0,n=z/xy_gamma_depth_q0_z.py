"""Plot the periodic XY-Gamma chain's QFI-certified depth for q=0, n=z.

Requires NumPy and Matplotlib. Writes 05_entanglement_depth_q0_z.png.
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


FIGURE_NAME = "05_entanglement_depth_q0_z.png"


@dataclass(frozen=True)
class Model:
    J: float
    gamma: float
    Gamma: float
    alpha: float = 0.0
    h: float = 0.0


def sector_ground_state(N, model, parity):
    """Return the lowest allowed energy and uniform z QFI in this JW sector."""
    a = model.J * model.gamma
    g = model.Gamma * (1 + model.alpha)
    d = model.Gamma * (1 - model.alpha)
    index = np.arange(N)
    shift = 0.5 if parity == 1 else 0.0  # APBC for even parity, PBC for odd.
    k = 2 * np.pi * (index + shift) / N
    opposite = (-index - int(2 * shift)) % N
    special = index == opposite  # Unpaired k = 0, pi.
    xi = model.J * np.cos(k) - model.h
    sin_k = np.sin(k)
    delta = (-g + 1j * a) * sin_k
    E = np.hypot(xi, abs(delta))
    epsilon = 2 * (E + d * sin_k)
    epsilon[special] = 2 * xi[special]

    occupation = (epsilon < 0).astype(int)
    if (-1) ** int(occupation.sum()) != parity:
        flip = np.argmin(abs(epsilon))
        occupation[flip] = 1 - occupation[flip]
    energy = float(epsilon @ (occupation - 0.5))

    # J_z = sum(sigma_z)/2 = N/2 - N_f, so the pure-state QFI is
    # 4 Var(N_f) = 8 sum_k |<c_k c_{-k}>|^2 (summing over both signs of k).
    R = 1 - occupation - occupation[opposite]
    p_k = np.divide(R * delta, 2 * E, out=np.zeros_like(delta), where=(E > 0) & ~special)
    return energy, float(8 * np.vdot(p_k, p_k).real)


def ground_qfi_z(N, model):
    """Evaluate the uniform z QFI in the lower-energy parity sector."""
    even = sector_ground_state(N, model, +1)
    odd = sector_ground_state(N, model, -1)
    return even[1] if even[0] <= odd[0] else odd[1]


def certified_depth(qfi, N):
    """Return the strict QFI lower bound on the entanglement depth."""
    # For uniform weights the k-producible bound is s*k**2 + r**2.
    # Keep the original tolerance of 1e-9 per spin at threshold crossings.
    reliable_qfi = qfi - 1e-9 * N
    for k in range(1, N):
        s, r = divmod(N, k)
        if reliable_qfi <= s * k**2 + r**2:
            return k
    return N


def scan_depth(model, N, alphas, fields):
    qfi = np.empty((len(fields), len(alphas)))
    depth = np.empty(qfi.shape, dtype=int)
    for i, h in enumerate(fields):
        for j, alpha in enumerate(alphas):
            point = replace(model, alpha=alpha, h=h)
            qfi[i, j] = ground_qfi_z(N, point)
            depth[i, j] = certified_depth(qfi[i, j], N)
    return qfi, depth


def plot_depth_map(output, model, N, points):
    alphas = np.linspace(-1, 1, points)
    fields = np.linspace(0, 2, points)
    qfi, depth = scan_depth(model, N, alphas, fields)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
    })
    fig, ax = plt.subplots(figsize=(5.1, 3.7), layout="constrained")
    # For this Gaussian state F_Q <= 2N, and even N gives B_2 = 2N.
    cmap = ListedColormap(["#edf1f5", "#29879d"])
    norm = BoundaryNorm([0.5, 1.5, 2.5], cmap.N)
    mesh = ax.pcolormesh(alphas, fields, depth, cmap=cmap, norm=norm, shading="nearest")
    colorbar = fig.colorbar(mesh, ax=ax, ticks=[1, 2], label="Certified entanglement depth")
    colorbar.minorticks_off()

    alpha_line = np.linspace(-1, 1, 401)
    a_squared = (model.J * model.gamma)**2
    g_squared = model.Gamma**2
    boundary_style = {"color": "#34414d", "linestyle": "--", "linewidth": 1}
    if g_squared:
        alpha_c = -a_squared / (4 * g_squared)
        if -1 <= alpha_c <= 1:
            alpha_line = np.sort(np.append(alpha_line, alpha_c))
            ax.vlines(alpha_c, 0, abs(model.J), **boundary_style)
    h_c = np.sqrt(model.J**2 + np.maximum(-a_squared - 4 * alpha_line * g_squared, 0))
    ax.plot(alpha_line, h_c, label="Thermodynamic phase boundary", **boundary_style)
    ax.legend(loc="upper right", frameon=False)
    ax.set(
        xlabel=r"$\alpha$", ylabel=r"$h$", xlim=(-1, 1), ylim=(0, 2),
        title=rf"XY–$\Gamma$ chain, $q=0$, $\mathbf{{n}}=\hat{{z}}$" "\n"
              rf"$N={N}$, $J={model.J:g}$, $\gamma={model.gamma:g}$, $\Gamma={model.Gamma:g}$",
    )
    fig.savefig(output, dpi=450)
    plt.close(fig)

    levels, counts = np.unique(depth, return_counts=True)
    print(f"F_Q / N range: {qfi.min() / N:.9f} to {qfi.max() / N:.9f}")
    print("Grid points by certified depth: " + ", ".join(
        f"{level}: {count}" for level, count in zip(levels, counts)
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--N", type=int, default=100, help="even ring size")
    parser.add_argument("--phase-points", type=int, default=101, help="grid points per axis")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent,
                        help="output directory (default: directory containing this script)")
    args = parser.parse_args()

    if args.N < 4 or args.N % 2:
        parser.error("--N must be even and at least 4")
    if args.phase_points < 2:
        parser.error("--phase-points must be at least 2")
    if not np.isfinite([args.J, args.gamma, args.Gamma]).all():
        parser.error("model parameters must be finite")

    model = Model(args.J, args.gamma, args.Gamma)
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve() / FIGURE_NAME
    print(f"Computing a {args.phase_points} x {args.phase_points} grid at N={args.N}", flush=True)
    plot_depth_map(output, model, args.N, args.phase_points)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
