"""Scan the normalized QFIM at q=0, q=pi and the normalized optimal q."""
import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from xy_gamma_core import XYGammaQFI, _maximum_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=512)
    parser.add_argument("--J", type=float, default=1.)
    parser.add_argument("--gamma", type=float, default=.6)
    parser.add_argument("--Gamma", type=float, default=.6)
    parser.add_argument("--alpha", type=float, default=-.5)
    parser.add_argument("--h-min", type=float, default=0.)
    parser.add_argument("--h-max", type=float, default=2.)
    parser.add_argument("--h-points", type=int, default=401)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    if not np.isfinite([args.h_min, args.h_max]).all() or args.h_min >= args.h_max or args.h_points < 2:
        parser.error("Use finite h_min < h_max and at least two field points.")
    solver = XYGammaQFI(args.N, args.J, args.gamma, args.Gamma)
    A = (args.J * args.gamma)**2 + 4 * args.alpha * args.Gamma**2
    hc = args.J if A >= 0 else np.sqrt(args.J**2 - A)
    h_grid = np.linspace(args.h_min, args.h_max, args.h_points)
    landmarks = [h for h in (args.J, hc) if args.h_min < h < args.h_max]
    fields = np.unique(np.r_[h_grid, landmarks])
    labels = ("q0", "qstar", "qpi")
    normalized = np.empty((len(labels), len(fields), 3, 3))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "qfim_vs_h.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "N", "J", "gamma", "Gamma", "alpha", "h", "q", "q_over_pi",
                         "width", "parity", "F_normalized_max", "F_raw_at_q", "q_raw_over_pi",
                         *[f"normalized_{a}{b}" for a in "xyz" for b in "xyz"],
                         *[f"raw_{a}{b}" for a in "xyz" for b in "xyz"]])
        for i, h in enumerate(fields):
            spectrum = solver.spectrum(args.alpha, h)
            q_star = _maximum_index(spectrum["normalized"])
            q_raw = _maximum_index(spectrum["raw"])
            for j, index in enumerate((0, q_star, args.N // 2)):
                norm = solver.to_lab(spectrum["components_normalized"][index], spectrum["axes"])
                raw = solver.to_lab(spectrum["components_raw"][index], spectrum["axes"])
                normalized[j, i] = norm
                writer.writerow([labels[j], args.N, args.J, args.gamma, args.Gamma,
                                 args.alpha, h, solver.q[index], solver.q[index]/np.pi,
                                 spectrum["width"][index], spectrum["parity"],
                                 spectrum["normalized"][index], spectrum["raw"][index],
                                 solver.q[q_raw]/np.pi, *norm.ravel(), *raw.ravel()])
    os.environ.setdefault("MPLCONFIGDIR", str(args.output / ".mplconfig"))
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    captions = (r"$q=0$", r"$q=q_\star(h)$", r"$q=\pi$")
    for label, caption, series in zip(labels, captions, normalized):
        fig, panels = plt.subplots(3, 3, figsize=(7.2, 5.3), sharex=True, layout="constrained")
        for (a, b), ax in np.ndenumerate(panels):
            values = series[:, a, b]
            ax.axhline(0, color="#d4dce4", lw=.7)
            if fields[0] < hc < fields[-1]:
                ax.axvline(hc, color="#9a6043", lw=.75, ls="--")
            if label == "q0" and a == b == 2 and A < 0 and fields[0] < args.J < fields[-1]:
                ax.axvline(args.J, color="#58636c", lw=.8, ls=":")
            ax.plot(fields, values, color="#245c7a", lw=1.)
            ax.set_title(fr"$\widetilde{{\mathcal{{F}}}}_{{{'xyz'[a]}{'xyz'[b]}}}$", loc="left")
            ax.set_xlim(fields[[0, -1]])
            ax.xaxis.set_major_locator(MaxNLocator(5))
            if np.any(values):
                ax.yaxis.set_major_locator(MaxNLocator(4))
            else:
                ax.set(ylim=(-.05, .05), yticks=[0])
        state = (fr"$N={args.N},\ J={args.J:g},\ \gamma={args.gamma:g},\ "
                 fr"\Gamma={args.Gamma:g},\ \alpha={args.alpha:g}$")
        fig.suptitle(caption + "\n" + state)
        fig.supxlabel(r"Magnetic field $h$")
        for ext in ("png", "pdf", "svg"):
            fig.savefig(args.output / f"qfim_{label}.{ext}", dpi=350)
        plt.close(fig)
    print(f"Completed {len(fields)} field points. Outputs: {args.output}")


if __name__ == "__main__":
    main()
