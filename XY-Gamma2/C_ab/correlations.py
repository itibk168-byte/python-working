"""Plot the nine connected Pauli correlations of the finite XY–Gamma ring."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from xy_gamma_core import XYGammaQFI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=2048)
    parser.add_argument("--r-max", type=int, default=48)
    parser.add_argument("--J", type=float, default=1.)
    parser.add_argument("--gamma", type=float, default=.6)
    parser.add_argument("--Gamma", type=float, default=.6)
    parser.add_argument("--alpha", type=float, default=-.5)
    parser.add_argument("--h", type=float, default=.4)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    if not 1 <= args.r_max <= args.N // 2:
        parser.error("--r-max must lie between 1 and N/2.")
    solver = XYGammaQFI(args.N, args.J, args.gamma, args.Gamma)
    half, axes, parity, energy, gap, _ = solver.correlations(args.alpha, args.h, args.r_max)
    covariances = solver.to_lab(half, axes)
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output / ".mplconfig"))
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    distances = np.arange(args.r_max + 1)
    columns = [f"C_{a}{b}" for a in "xyz" for b in "xyz"]
    np.savetxt(args.output / "correlations.csv",
               np.column_stack((distances, covariances.reshape(-1, 9))),
               delimiter=",", header="r," + ",".join(columns), comments="", fmt=["%d"] + ["%.16g"] * 9)
    fig, panels = plt.subplots(3, 3, figsize=(7.2, 5.3), sharex=True, layout="constrained")
    for (a, b), ax in np.ndenumerate(panels):
        vals = covariances[1:, a, b]
        ax.axhline(0, color="#d4dce4", lw=.7)
        ax.plot(distances[1:], vals, color="#245c7a", lw=.95, marker="o", ms=2.2)
        ax.set_title(fr"$C_{{{'xyz'[a]}{'xyz'[b]}}}(r)$", loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        if np.any(vals):
            ax.yaxis.set_major_locator(MaxNLocator(4))
        else:
            ax.set(ylim=(-.05, .05), yticks=[0])
    fig.suptitle(fr"$N={args.N},\ J={args.J:g},\ \gamma={args.gamma:g},\ "
                 fr"\Gamma={args.Gamma:g},\ \alpha={args.alpha:g},\ h={args.h:g}$")
    fig.supxlabel(r"Site separation $r$")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(args.output / f"correlations.{ext}", dpi=350)
    plt.close(fig)
    print(f"p={parity:+d}, E={energy:.12g}, sector gap={gap:.6g}. Outputs: {args.output}")


if __name__ == "__main__":
    main()
