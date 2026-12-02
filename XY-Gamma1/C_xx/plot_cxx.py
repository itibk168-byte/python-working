"""Calculate the infinite-chain XY-Gamma C_xx(r) and save one PNG.

Install with: python -m pip install numpy scipy matplotlib
Run with: python plot_cxx.py --h 0.40 --r-max 192 --fit-start 48
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import least_squares
from scipy.special import roots_legendre

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_OUTPUT = Path(r"D:\python-code\python-working\XY-Gamma1\C_xx\figure\C_xx.png")


def majorana_blocks(J, gamma, Gamma, alpha, h, r_max, order):
    """Return M_ab(r) = i <w_(0,a) w_(r,b)> for distinct Majoranas.

    The Majorana components are w_(j,0) = c_j^dagger + c_j and
    w_(j,1) = i(c_j^dagger - c_j). The on-site diagonal is set to zero.
    """
    b_squared = -(J * gamma) ** 2 - 4 * alpha * Gamma**2
    pairing = np.hypot(J * gamma, Gamma * (1 + alpha))
    boundaries = [0.0, np.pi]
    if b_squared > 0:
        h_c = np.sqrt(J**2 + b_squared)
        if abs(h) < h_c:
            chi = np.arccos(h / h_c)
            delta = np.arctan2(np.sqrt(b_squared), J)
            boundaries.extend([abs(chi - delta), min(chi + delta, 2 * np.pi - chi - delta)])
    if abs(h) < J:
        boundaries.append(np.arccos(h / J))
    if pairing > 0:
        # Extra breakpoints resolve the rotation of the spinor near k=0 and pi.
        for band_edge, direction, gap in ((0.0, 1, abs(h - J)), (np.pi, -1, abs(h + J))):
            width = gap / pairing
            if 0 < width < 0.1:
                boundaries.extend(band_edge + direction * width * np.array([1, 10]))
    boundaries = np.unique(boundaries)

    onsite = np.array([[0.0, -2 * h], [2 * h, 0.0]])
    bond = np.array([[2 * alpha * Gamma, J * (1 - gamma)],
                     [-J * (1 + gamma), -2 * Gamma]])
    distances = np.arange(r_max + 1)
    nodes, weights = roots_legendre(order)
    blocks = np.zeros((r_max + 1, 2, 2))
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        midpoint = (left + right) / 2
        half_width = (right - left) / 2
        k = midpoint + half_width * nodes
        phase = np.exp(1j * k[:, None, None])

        # The occupied BdG modes are selected by the signs of the original
        # Hamiltonian eigenvalues. In the blocked region the sign is ±I.
        kernel = 1j * (onsite + bond * phase - bond.T * phase.conj())
        energies, vectors = np.linalg.eigh(kernel)
        sign = (vectors * np.sign(energies)[:, None, :]) @ vectors.conj().swapaxes(1, 2)
        # Majorana particle-hole symmetry combines k and -k.
        phase_r = np.exp(-1j * distances[:, None] * k)
        coefficient = phase_r * (half_width * weights / np.pi)
        blocks += (coefficient @ (1j * sign.reshape(-1, 4))).real.reshape(-1, 2, 2)

    blocks[0] = (blocks[0] - blocks[0].T) / 2
    return blocks


def pfaffian(matrix):
    """Compute the signed Pfaffian by skew elimination with partial pivoting."""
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
        x = work[i, i + 2:]
        y = work[i + 1, i + 2:]
        work[i + 2:, i + 2:] += (np.outer(y, x) - np.outer(x, y)) / pivot
    return result


def calculate_cxx(J, gamma, Gamma, alpha, h, r_max):
    """Compute the laboratory-axis C_xx, returning values at r=0,...,r_max."""
    order = max(192, r_max + 32)
    args = (J, gamma, Gamma, alpha, h, r_max)
    previous = majorana_blocks(*args, order)
    for factor in (2, 4, 8, 16):
        blocks = majorana_blocks(*args, factor * order)
        if np.max(np.abs(blocks - previous)) < 2e-10:
            break
        previous = blocks
    else:
        raise RuntimeError("Majorana quadrature did not converge at these parameters.")

    # The first 2r entries of this interleaved list are
    # w_(0,1), w_(1,0), w_(1,1), ..., w_(r,0).
    indices = np.arange(1, 2 * r_max + 1)
    sites, components = indices // 2, indices % 2
    separations = sites[None, :] - sites[:, None]
    upper = np.triu(
        blocks[np.abs(separations), components[:, None], components[None, :]], 1
    )
    contractions = upper - upper.T

    cxx = np.ones(r_max + 1)
    for r in range(1, r_max + 1):
        # The spin string contributes (-i)^r, and M uses i<w_a w_b>.
        cxx[r] = (-1) ** r * pfaffian(contractions[:2 * r, :2 * r])
    return cxx


def fit_tail(r, cxx):
    """Fit p, q, A_c and A_s, using linear least squares for the amplitudes."""
    r_scale = float(r[0])
    scaled_r = r / r_scale
    fft_points = max(4096, 2 ** (len(r) * 16 - 1).bit_length())
    spectrum = np.fft.rfft(np.hanning(len(r)) * np.sqrt(scaled_r) * cxx, n=fft_points)
    q_seed = 2 * np.pi * np.argmax(np.abs(spectrum)) / fft_points

    def basis(exponent, q):
        return scaled_r[:, None] ** (-exponent) * np.column_stack(
            (np.cos(q * r), np.sin(q * r))
        )

    def residual(shape):
        design = basis(*shape)
        amplitudes, *_ = np.linalg.lstsq(design, cxx, rcond=None)
        return design @ amplitudes - cxx

    result = least_squares(
        residual, [0.5, q_seed], bounds=([0.0, 0.0], [4.0, np.pi]),
        x_scale=[1.0, 1.0 / len(r)], ftol=1e-11, xtol=1e-11, gtol=1e-11,
    )
    if not result.success:
        raise RuntimeError(f"Tail fit did not converge: {result.message}")
    exponent, q = result.x
    design = basis(exponent, q)
    amplitudes, *_ = np.linalg.lstsq(design, cxx, rcond=None)
    amplitude_cos, amplitude_sin = amplitudes * r_scale**exponent
    relative_error = np.linalg.norm(design @ amplitudes - cxx) / np.linalg.norm(cxx)
    return exponent, q, amplitude_cos, amplitude_sin, relative_error, design @ amplitudes


def plot_cxx(args, cxx, fit):
    """Draw the correlation and write exactly one PNG."""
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
    fig.subplots_adjust(left=0.115, right=0.97, bottom=0.18, top=0.78)
    r = np.arange(1, args.r_max + 1)
    ax.axhline(0, color="#a2aeb8", linewidth=0.7, zorder=1)
    ax.plot(r, cxx[1:], color="#235477", linewidth=0.75, marker="o",
            markersize=2.0, label=r"Wick–Pfaffian $C_{xx}$", zorder=3)

    if fit is not None:
        exponent, q, _, _, _, predicted = fit
        ax.plot(r[args.fit_start - 1:], predicted, color="#bd502d", linewidth=1.05,
                linestyle=(0, (3.1, 2.4)), zorder=4, alpha=0.90,
                label=rf"Tail fit ($p={exponent:.3f}$, $q/\pi={q / np.pi:.5f}$)")

    ax.set(xlim=(0, args.r_max + max(1, 0.005 * args.r_max)), xlabel="Separation $r$ (lattice sites)",
           ylabel=r"$C_{xx}(r)=\langle\sigma^x_0 \sigma^x_r\rangle$")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(7, integer=True))
    ax.tick_params(direction="out", length=3.5, width=0.75, pad=4)
    fig.text(0.115, 0.93, r"Transverse correlation in the $XY$–$\Gamma$ chain",
             fontsize=14, fontweight="bold")
    fig.text(0.115, 0.855,
             rf"$J={args.J:g},\ \gamma={args.gamma:g},\ \Gamma={args.Gamma:g},"
             rf"\ \alpha={args.alpha:g},\ h={args.h:g}$", color="#485967")
    ax.legend(loc="upper right", fontsize=9.2, handlelength=2.25)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format="png", dpi=450, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=-0.5)
    parser.add_argument("--h", type=float, default=0.4)
    parser.add_argument("--r-max", type=int, default=192)
    parser.add_argument("--fit-start", type=int, default=48)
    parser.add_argument("--no-fit", action="store_true", help="Plot raw C_xx only.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.J <= 0 or args.r_max < 1:
        parser.error("Use J > 0 and r-max >= 1.")
    if args.output.suffix.lower() != ".png":
        parser.error("Output must have a .png extension.")

    b_squared = -(args.J * args.gamma) ** 2 - 4 * args.alpha * args.Gamma**2
    use_fit = not args.no_fit and b_squared > 0 and args.h**2 < args.J**2 + b_squared
    if use_fit and not 1 <= args.fit_start <= args.r_max - 7:
        parser.error("The fitting interval must contain at least eight distances. "
                     "Set --fit-start or use --no-fit.")
    cxx = calculate_cxx(args.J, args.gamma, args.Gamma, args.alpha, args.h, args.r_max)
    fit = None
    if use_fit:
        r = np.arange(args.fit_start, args.r_max + 1)
        tail = cxx[args.fit_start:]
        if np.linalg.norm(tail) > 0:
            fit = fit_tail(r, tail)
            exponent, q, amplitude_cos, amplitude_sin, relative_error, _ = fit
            print(f"Fit r={args.fit_start}..{args.r_max}: p={exponent:.8f}, "
                  f"q/pi={q / np.pi:.8f}, A_c={amplitude_cos:.8f}, "
                  f"A_s={amplitude_sin:.8f}, "
                  f"relative L2 error={relative_error:.3e}")
    plot_cxx(args, cxx, fit)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
