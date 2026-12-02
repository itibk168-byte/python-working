"""Compute C_yy(r) and provide the shared implementation for all spin components.

Keep this script and the other plot_c*.py scripts together. They use the
original ground-state Majorana quadrature and signed Pfaffian in plot_cxx.py.
Requires NumPy, SciPy and Matplotlib.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from plot_cxx import fit_tail, majorana_blocks, pfaffian, plt


TRANSVERSE = {"yy", "xy", "yx"}
MIXED_PARITY = {"xz", "zx", "yz", "zy"}
FIGURE_DIR = Path(r"D:\python-code\python-working\XY-Gamma1\C_xx\figure")


def ground_state_blocks(J, gamma, Gamma, alpha, h, r_max):
    """Converge the momentum quadrature for the infinite-chain state."""
    order = max(192, r_max + 32)
    parameters = (J, gamma, Gamma, alpha, h, r_max)
    previous = majorana_blocks(*parameters, order)
    for factor in (2, 4, 8, 16):
        blocks = majorana_blocks(*parameters, factor * order)
        if np.max(np.abs(blocks - previous)) < 2e-10:
            return blocks
        previous = blocks
    raise RuntimeError("Majorana quadrature did not converge.")


def calculate_component(component, blocks, r_max, raw_zz=False):
    """Return ordered correlations at r=1,...,r_max.

    For zz, return the connected value unless raw_zz is set. The blocks use
    M_ab(r) = i <w_(0,a) w_(r,b)> with w=(U,iV). The left and right Pauli
    components are ordered, so in general C_xy(r) and C_yx(r) differ.
    """
    if component in MIXED_PARITY:
        # The product carries odd spin parity, so its expectation is zero.
        return np.zeros(r_max)

    if component == "zz":
        # The pair at r>0 gives m_z**2 - det(M(r)) by Wick's theorem.
        values = -np.linalg.det(blocks[1:r_max + 1])
        if raw_zz:
            values += blocks[0, 0, 1] ** 2
        return values

    left, right = component
    values = np.empty(r_max)
    for r in range(1, r_max + 1):
        # Original Jordan-Wigner order: left endpoint, pairs U_j,iV_j,
        # right endpoint. Index the last Majorana by the right component.
        indices = np.arange(1, 2 * r + 1)
        indices[0] = int(left == "x")
        indices[-1] = 2 * r + int(right == "y")
        sites, species = indices // 2, indices % 2
        separation = sites[None, :] - sites[:, None]
        upper = np.triu(blocks[np.abs(separation), species[:, None], species[None, :]], 1)
        # Relative to a left X, a left Y gives an extra minus sign.
        spin_sign = (-1) ** (r + int(left == "y"))
        values[r - 1] = spin_sign * pfaffian(upper - upper.T)
    return values


def fit_zz_tail(r, values):
    """Fit the connected r^(-p) * [A0 + Ac cos(q*r) + As sin(q*r)]."""
    r0 = float(r[0])
    distance = r / r0
    compensated = distance**2 * values
    centered = compensated - compensated.mean()
    fft_points = max(4096, 2 ** (len(r) * 16 - 1).bit_length())
    spectrum = np.fft.rfft(np.hanning(len(r)) * centered, n=fft_points)
    q_seed = 2 * np.pi * np.argmax(np.abs(spectrum)) / fft_points

    def linear_fit(exponent, q):
        harmonics = np.column_stack((np.ones_like(r), np.cos(q * r), np.sin(q * r)))
        design = distance[:, None] ** (-exponent) * harmonics
        coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        return coefficients, design @ coefficients

    def residual(shape):
        return (linear_fit(*shape)[1] - values) / np.linalg.norm(values)

    result = least_squares(
        residual, [2.0, q_seed], bounds=([0.0, 0.0], [4.0, np.pi]),
        x_scale=[1.0, 1.0 / len(r)], ftol=1e-11, xtol=1e-11, gtol=1e-11,
    )
    if not result.success:
        raise RuntimeError(f"Longitudinal fit did not converge: {result.message}")
    exponent, q = result.x
    coefficients, predicted = linear_fit(exponent, q)
    baseline, amplitude_cos, amplitude_sin = coefficients * r0**exponent
    relative_error = np.linalg.norm(predicted - values) / np.linalg.norm(values)
    return (exponent, q, amplitude_cos, amplitude_sin, relative_error, predicted), baseline


def evaluate(component, args, blocks=None):
    """Compute the plotted data and fit, using supplied ground-state blocks if available."""
    if blocks is None and component not in MIXED_PARITY:
        blocks = ground_state_blocks(args.J, args.gamma, args.Gamma, args.alpha, args.h, args.r_max)
    values = calculate_component(component, blocks, args.r_max)

    fit = None
    baseline = None
    b_squared = -(args.J * args.gamma) ** 2 - 4 * args.alpha * args.Gamma**2
    in_chiral_phase = b_squared > 0 and args.h**2 < args.J**2 + b_squared
    if in_chiral_phase and not args.no_fit and component not in MIXED_PARITY:
        r = np.arange(args.fit_start, args.r_max + 1)
        tail = values[args.fit_start - 1:]
        if np.linalg.norm(tail) > 1e-14:
            if component == "zz":
                fit, baseline = fit_zz_tail(r, tail)
            else:
                fit = fit_tail(r, tail)

    if component == "zz" and args.raw:
        mean_squared = blocks[0, 0, 1] ** 2
        values += mean_squared
        if fit is not None:
            fit = (*fit[:-1], fit[-1] + mean_squared)
    return values, fit, baseline


def draw(component, args, values, fit):
    """Save one figure with the same axis conventions as C_xx."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "text.color": "#182530",
        "axes.labelcolor": "#182530",
        "xtick.color": "#182530",
        "ytick.color": "#182530",
    })
    fig, ax = plt.subplots(figsize=(7.2, 3.65))
    fig.subplots_adjust(left=0.125, right=0.97, bottom=0.18, top=0.77)
    r = np.arange(1, args.r_max + 1)
    label = rf"$C_{{{component}}}$"
    ax.axhline(0, color="#a2aeb8", linewidth=0.7, zorder=1)
    method = "Parity symmetry" if component in MIXED_PARITY else "Wick–Pfaffian"
    if component == "zz":
        method = "Wick contractions"
    ax.plot(r, values, color="#235477", linewidth=0.75,
            marker=None if component in MIXED_PARITY else "o", markersize=2.0,
            label=rf"{method} {label}", zorder=3)
    if fit is not None:
        exponent, q, _, _, _, prediction = fit
        ax.plot(r[args.fit_start - 1:], prediction, color="#bd502d", linewidth=1.05,
                linestyle=(0, (3.1, 2.4)), zorder=4, alpha=0.90,
                label=rf"Tail fit ($p={exponent:.3f}$, $q/\pi={q / np.pi:.5f}$)")
    if component in MIXED_PARITY:
        ax.set_ylim(-0.10, 0.10)
        ax.set_yticks([-0.1, 0.0, 0.1])
        ax.text(0.04, 0.62, rf"$C_{{{component}}}(r)=0$", transform=ax.transAxes, fontsize=12)

    subtitle = "Spin correlation"
    if component == "zz" and not args.raw:
        subtitle = "Connected spin correlation"
    ax.set(xlim=(0, args.r_max + max(1, 0.005 * args.r_max)),
           xlabel="Separation $r$ (lattice sites)", ylabel=rf"$C_{{{component}}}(r)$")
    ax.locator_params(axis="x", nbins=7, integer=True)
    ax.tick_params(direction="out", length=3.5, width=0.75, pad=4)
    fig.text(0.125, 0.93, rf"{subtitle} {label} in the $XY$–$\Gamma$ chain",
             fontsize=14, fontweight="bold")
    fig.text(0.125, 0.85,
             rf"$J={args.J:g},\ \gamma={args.gamma:g},\ \Gamma={args.Gamma:g},"
             rf"\ \alpha={args.alpha:g},\ h={args.h:g}$", color="#485967")
    if component == "zz" and fit is not None and not args.raw:
        # Keep the actual correlation on the main axes and show the resolved
        # longitudinal oscillations in the same PNG on the inset.
        tail_r = r[args.fit_start - 1:]
        inset = ax.inset_axes([0.55, 0.19, 0.41, 0.50])
        inset.plot(tail_r, tail_r**2 * values[args.fit_start - 1:], color="#235477",
                   linewidth=0.65, marker="o", markersize=1.35)
        inset.plot(tail_r, tail_r**2 * fit[-1], color="#bd502d", linewidth=0.75,
                   linestyle=(0, (3.1, 2.4)))
        inset.set(xlabel=r"$r$", ylabel=r"$r^2 C_{zz}(r)$")
        inset.xaxis.label.set_size(7.5)
        inset.yaxis.label.set_size(7.5)
        inset.tick_params(labelsize=7, length=2.2, pad=2)
        inset.locator_params(axis="x", nbins=4, integer=True)
        inset.locator_params(axis="y", nbins=4)
    legend_location = "lower left" if component == "zz" else "best"
    ax.legend(loc=legend_location, fontsize=9.2, handlelength=2.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format="png", dpi=450, facecolor="white")
    plt.close(fig)


def main(component="yy"):
    parser = argparse.ArgumentParser(description=f"Calculate C_{component}(r) and save one PNG.")
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=-0.5)
    parser.add_argument("--h", type=float, default=0.4)
    parser.add_argument("--r-max", type=int, default=192)
    parser.add_argument("--fit-start", type=int, default=48)
    parser.add_argument("--no-fit", action="store_true", help="Plot without the tail fit.")
    if component == "zz":
        parser.add_argument("--raw", action="store_true",
                            help="Add back the squared ground-state magnetization.")
    else:
        parser.set_defaults(raw=False)
    parser.add_argument("--output", type=Path, default=FIGURE_DIR / f"C_{component}.png")
    args = parser.parse_args()
    if args.J <= 0 or args.r_max < 1:
        parser.error("Use J > 0 and r-max >= 1.")
    if args.output.suffix.lower() != ".png":
        parser.error("Output must have a .png extension.")

    b_squared = -(args.J * args.gamma) ** 2 - 4 * args.alpha * args.Gamma**2
    in_chiral_phase = b_squared > 0 and args.h**2 < args.J**2 + b_squared
    if in_chiral_phase and not args.no_fit and component not in MIXED_PARITY:
        if not 1 <= args.fit_start <= args.r_max - 7:
            parser.error("The fit needs eight distances. Change --fit-start or use --no-fit.")

    values, fit, baseline = evaluate(component, args)
    if component in MIXED_PARITY:
        print(f"C_{component}(r)=0 by parity symmetry.")
    if fit is not None:
        exponent, q, ac, ass, error, _ = fit
        print(f"C_{component}, fit r={args.fit_start}..{args.r_max}: p={exponent:.8f}, "
              f"q/pi={q / np.pi:.8f}, A_c={ac:.8g}, A_s={ass:.8g}, "
              f"relative L2 error={error:.3e}")
        if baseline is not None:
            print(f"Longitudinal nonoscillating amplitude A_0={baseline:.8g}")
    draw(component, args, values, fit)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
