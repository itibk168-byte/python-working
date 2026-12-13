"""Fermi-endpoint comparison used by entanglement.py --qstar-comparison."""

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from xy_gamma_core import XYGammaQFI


J, GAMMA_XY, GAMMA = 1.0, 0.6, 0.6
ALPHA_CRITICAL = -(J * GAMMA_XY) ** 2 / (4 * GAMMA**2)
SIZES = (256, 512)
FIELD_ALPHA = -0.5
EXCHANGE_FIELD = 0.4
INK, BLUE, TEAL, COPPER, GRAY = '#252b35', '#284e78', '#217868', '#a74d30', '#727b84'


def critical_field(alpha):
    return np.sqrt(J**2 - (J * GAMMA_XY) ** 2 - 4 * alpha * GAMMA**2)


def fermi_comparison(alpha, h):
    """Unfold the right endpoint through zero, then fold physical q into [0, π]."""
    if alpha >= ALPHA_CRITICAL or h >= critical_field(alpha):
        return dict.fromkeys(('KL_over_pi', 'KR_over_pi', 'KR_signed_over_pi',
                              'q_pitch_over_pi', 'q_width_over_pi', 'q_zz_over_pi'), np.nan)
    hc = critical_field(alpha)
    chi = np.arccos(h / hc)
    delta = np.arccos(J / hc)
    left = -chi - delta
    right_signed = delta - chi
    right = -abs(right_signed)
    q_zz = abs(left + right) if h <= J else right - left
    return {
        'KL_over_pi': left / np.pi,
        'KR_over_pi': right / np.pi,
        'KR_signed_over_pi': right_signed / np.pi,
        'q_pitch_over_pi': 1.0 - delta / np.pi,
        'q_width_over_pi': 1.0 - (right - left) / (2 * np.pi),
        'q_zz_over_pi': q_zz / np.pi,
    }


def scan_comparison():
    """Compute the two parameter cuts and retain each finite-N maximizer."""
    fields = np.unique(np.r_[np.linspace(0., 2., 61), .4, 1., 1.02, 1.05, 1.08,
                              1.13, 1.15, 1.16, critical_field(FIELD_ALPHA)])
    exchanges = np.unique(np.r_[np.linspace(-1., .25, 52), -.95, -.75, -.5,
                                 -.3, -.26, -.255, ALPHA_CRITICAL])
    cuts = (
        ('field', [(FIELD_ALPHA, float(h)) for h in fields]),
        ('exchange', [(float(alpha), EXCHANGE_FIELD) for alpha in exchanges]),
    )
    rows = []
    profiles = []
    for n in SIZES:
        solver = XYGammaQFI(n, J=J, gamma=GAMMA_XY, Gamma=GAMMA)
        for name, points in cuts:
            for alpha, h in points:
                spectrum = solver.spectrum(alpha, h)
                q_values = spectrum['q'] / np.pi
                i = int(np.argmax(spectrum['normalized']))
                j = int(np.argmax(spectrum['raw']))
                optimum_axis = int(np.argmax(spectrum['components_normalized'][i]))
                rows.append({
                    'cut': name, 'N': n, 'alpha': alpha, 'h': h,
                    'q_star_over_pi': q_values[i], 'q_raw_over_pi': q_values[j],
                    'F_norm_star': spectrum['normalized'][i], 'F_raw_star': spectrum['raw'][j],
                    'optimal_channel': ('xy_easy', 'xy_hard', 'z')[optimum_axis],
                    'width_over_N': spectrum['width'][i] / n,
                    'parity': spectrum['parity'],
                    **fermi_comparison(alpha, h),
                })
        if n == max(SIZES):
            for h in (1.5, 2.0):
                spectrum = solver.spectrum(FIELD_ALPHA, h)
                q_values = spectrum['q'] / np.pi
                for q, normalized, raw, width in zip(
                    q_values, spectrum['normalized'], spectrum['raw'], spectrum['width'], strict=True
                ):
                    profiles.append({'N': n, 'alpha': FIELD_ALPHA, 'h': h, 'q_over_pi': q,
                                     'F_norm_per_site': normalized / n, 'F_raw_per_site': raw / n,
                                     'width_over_N': width / n})
    return rows, profiles


def panel_labels(ax_list):
    for axis, label in zip(ax_list, 'abcd', strict=True):
        axis.text(-0.13, 1.10, label, transform=axis.transAxes, fontsize=9,
                  color=INK, weight='bold', va='top')


def draw_cut(ax, rows, name):
    key = {'field': 'h', 'exchange': 'alpha'}[name]
    for n, mk, scale, col in ((256, 'o', 16, BLUE), (512, '.', 17, COPPER)):
        selected = [r for r in rows if r['cut'] == name and r['N'] == n]
        x = np.array([r[key] for r in selected])
        if n == max(SIZES):
            for item, ls, col2 in [('q_pitch_over_pi', '-', INK),
                                   ('q_width_over_pi', '--', TEAL),
                                   ('q_zz_over_pi', ':', GRAY)]:
                ax.plot(x, [r[item] for r in selected], ls=ls, color=col2, lw=.95, zorder=2)
            ax.scatter(x, [r['q_raw_over_pi'] for r in selected], s=15, marker='+',
                       linewidths=.65, color=TEAL, zorder=2.5)
        ax.scatter(x, [r['q_star_over_pi'] for r in selected], s=scale, marker=mk,
                   facecolors='none' if n == 256 else col, edgecolors=col, linewidths=.52, zorder=4)
    if name == 'field':
        ax.axvline(J, color=GRAY, lw=.7, alpha=.5)
        ax.axvline(critical_field(FIELD_ALPHA), color=INK, lw=.75, alpha=.55)
        ax.text(.35, .09, 'Chiral', ha='center', transform=ax.transAxes)
        ax.text(.80, .09, 'PM', ha='center', transform=ax.transAxes)
        ax.set(xlabel=r'Field $h$ at $\alpha=-0.5$', xlim=(-.01, 2.01))
    else:
        ax.axvline(ALPHA_CRITICAL, color=INK, lw=.75, alpha=.55)
        ax.text(.33, .07, 'Chiral', ha='center', transform=ax.transAxes)
        ax.text(.79, .07, 'AFM', ha='center', transform=ax.transAxes)
        ax.set(xlabel=r'Exchange ratio $\alpha$ at $h=0.4$', xlim=(-1.015, .273))
    ax.set(ylabel=r'Wave vector divided by $\pi$', ylim=(0., 1.05), yticks=np.linspace(0, 1, 5))


def draw_profile(ax, profiles, h):
    rows = [r for r in profiles if r['h'] == h]
    q = np.array([r['q_over_pi'] for r in rows])
    original = np.array([r['F_raw_per_site'] for r in rows])
    normalized = np.array([r['F_norm_per_site'] for r in rows])
    ax.plot(q, original, color=TEAL, ls='--', lw=.85, label='Raw')
    ax.plot(q, normalized, color=BLUE, lw=.9, label='Normalized')
    i, j = np.argmax(normalized), np.argmax(original)
    ax.plot(q[j], original[j], '+', color=TEAL, markersize=5, clip_on=False, zorder=4)
    ax.plot(q[i], normalized[i], 'o', color=COPPER, markersize=3.2, clip_on=False, zorder=4)
    ax.set(xlim=(0, 1), xlabel=r'Modulation $q/\pi$', ylabel='Optimal QFI per site',
           title=rf'PM phase at $h={h:g}$, $\alpha=-0.5$')
    ax.set_ylim(bottom=0)


def plot_comparison(rows, profiles, stem):
    with mpl.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 7, 'axes.spines.right': False, 'axes.spines.top': False,
                         'axes.linewidth': .7, 'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'legend.frameon': False}):
        figure, ax = plt.subplots(2, 2, figsize=(7.15, 4.60))
        figure.subplots_adjust(left=.10, right=.97, bottom=.10, top=.82, wspace=.35, hspace=.65)
        draw_cut(ax[0, 0], rows, 'field')
        draw_cut(ax[0, 1], rows, 'exchange')
        draw_profile(ax[1, 0], profiles, 1.5)
        draw_profile(ax[1, 1], profiles, 2.0)
        panel_labels(ax.ravel())
        ax[1, 0].legend(loc='upper left', fontsize=6.4)
        common_legend = [
            Line2D([], [], marker='o', markerfacecolor='none', markeredgecolor=BLUE, ls='none',
                   markersize=4, label=r'$q_\star$ ($N=256$)'),
            Line2D([], [], marker='.', color=COPPER, ls='none', markersize=6,
                   label=r'$q_\star$ ($N=512$)'),
            Line2D([], [], marker='+', color=TEAL, ls='none', markersize=5,
                   label=r'$q_{\rm raw}$ ($N=512$)'),
            Line2D([], [], color=INK, label=r'$q_{\rm F}=\pi-\delta$'),
            Line2D([], [], color=TEAL, ls='--', label=r'$\pi-(K_R-K_L)/2$'),
            Line2D([], [], color=GRAY, ls=':', label=r'Longitudinal $q_{zz}$'),
        ]
        figure.legend(handles=common_legend, ncol=3, loc='upper center', bbox_to_anchor=(.52, .95))
        for fmt in ('png', 'pdf', 'svg'):
            figure.savefig(stem.with_suffix(f'.{fmt}'), dpi=400)
        plt.close(figure)


def save_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    report = {}
    for n in SIZES:
        for cut in ('field', 'exchange'):
            selected = [r for r in rows if r['N'] == n and r['cut'] == cut]
            chiral = [r for r in selected if np.isfinite(r['q_pitch_over_pi'])]
            distances = [abs(r['q_star_over_pi'] - r['q_pitch_over_pi']) for r in chiral]
            report[f'{cut}_{n}'] = {
                'sample_count': len(selected), 'chiral_count': len(chiral),
                'maximum_error_in_grid_intervals': float(max(distances) * n / 2),
                'median_error_in_grid_intervals': float(np.median(distances) * n / 2),
                'within_one_grid_interval': int(np.count_nonzero(np.array(distances) * n / 2 <= 1 + 1.e-8)),
                'argmax_channel_z_chiral_count': sum(r['optimal_channel']=='z' for r in chiral),
                'worst_cases': sorted(chiral, key=lambda r: abs(r['q_star_over_pi'] - r['q_pitch_over_pi']),
                                      reverse=True)[:2],
            }
    return report


def run_comparison(output):
    """Create the wave-vector figure, its source tables, and numerical checks."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, profiles = scan_comparison()
    report = summarize(rows)
    stem = output / 'qstar_fermi_comparison'
    save_table(stem.with_suffix('.csv'), rows)
    save_table(output / 'qstar_pm_profiles.csv', profiles)
    stem.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    plot_comparison(rows, profiles, stem)
    return report
