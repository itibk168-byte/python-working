r"""Exact-ground-state wavefunction Monte Carlo for the periodic XY-Gamma chain.

Python >= 3.10. Dependencies: numpy, scipy. Optional plotting: matplotlib.

Quick start
    python xy_gamma_qmc.py --validate
    python xy_gamma_qmc.py --N 32 --alphas -0.5 -0.3 0.5 \
        --samples 20000 --blocks 40 --reference --plot

--plot saves separate QFI_qmc.png and nQFI_qmc.png figures.
Default figure directory: D:\python-code\python-working\XY-Gamma1\QMC
Use --figure-output to choose a different figure directory.

H = sum_j [J(1+gamma) X_j X_(j+1)/2 + J(1-gamma) Y_j Y_(j+1)/2
           + Gamma (X_j Y_(j+1) + alpha Y_j X_(j+1)) + h Z_j].
G(q,n) = sum_(j=1)^N cos(q*j) n.sigma_j / 2.
QFI = 4 Var(G), nQFI = QFI / sum_j cos(q*j)^2; fQ = QFI/N.

The state is the EXACT Gaussian ground state in a physical parity sector.
Quantum observables are estimated from independent |psi(x)|^2 samples.
No imaginary-time projection or variational optimization is performed.
--reference additionally computes deterministic Wick/Pfaffian benchmarks.
These benchmarks do not enter the Monte Carlo estimates.
Only pure states are supported. 4 Var(G) is not a mixed-state QFI formula.

Algorithm
    1. Fourier/Bogoliubov diagonalization selects a pure physical parity state.
    2. Sequential Gaussian measurements sample spin-z configurations independently.
    3. A particle/hole chart gives every two-spin-flip amplitude ratio at once.
    4. Local estimators of XX, YY, symmetric XY and ZZ are averaged over the ring.
    5. Equal-block jackknife estimates QFI, its spin-direction maximum and errors.

Conventions
    fQ is the density F_Q/N. nQFI uses the actual sum of squared local weights.
    CSV K_xy is an off-diagonal covariance, which can have either sign.
    F_111 uses the unit direction (1,1,1)/sqrt(3), at each sampled q.
    Jackknife errors are pointwise. Different q values share the same samples.
    A maximum selected from the noisy q grid has an additional selection effect.
    Rerun with more samples or independent seeds to assess statistical convergence.
    --parity auto selects even parity when the sector splitting is unresolved.
    Runtime scales as O(samples*N^3); default N=32 is a practical demonstration.
"""

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

# Small matrices run faster with one BLAS thread. Set before importing NumPy.
for thread_variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(thread_variable, "1")

import numpy as np
from scipy.linalg import eigh, solve


@dataclass(frozen=True)
class Model:
    N: int = 32
    J: float = 1.0
    gamma: float = 0.6
    Gamma: float = 0.6
    alpha: float = -0.5
    h: float = 0.4

    def __post_init__(self):
        if self.N < 4 or self.N % 2:
            raise ValueError("N must be an even integer >= 4.")
        if not all(np.isfinite(v) for v in
                   (self.J, self.gamma, self.Gamma, self.alpha, self.h)):
            raise ValueError("All couplings must be finite.")


def pfaffian(matrix):
    """Pivoted Pfaffian of a complex antisymmetric matrix; pf(empty)=1."""
    work = np.array(matrix, dtype=complex, copy=True)
    result = 1.0 + 0.0j
    for row in range(0, len(work), 2):
        column = row + 1 + int(np.argmax(np.abs(work[row, row + 1:])))
        if abs(work[row, column]) < 1e-14:
            return 0.0j
        if column != row + 1:
            work[[row + 1, column]] = work[[column, row + 1]]
            work[:, [row + 1, column]] = work[:, [column, row + 1]]
            result = -result
        pivot = work[row, row + 1]
        result *= pivot
        first = work[row, row + 2:].copy()
        second = work[row + 1, row + 2:].copy()
        work[row + 2:, row + 2:] += (
            np.outer(second, first) - np.outer(first, second)
        ) / pivot
    return result


def sector_state(model, parity):
    """Fill BdG modes and impose the physical JW parity before comparing energies."""
    n = model.N
    indices = np.arange(-n // 2, n // 2)
    k = (2 * indices + (1 if parity == 1 else 0)) * np.pi / n
    partner = np.argmin(
        abs(np.exp(1j * k[:, None]) - np.exp(-1j * k[None, :])), axis=1
    )
    special = np.isclose(np.sin(k), 0) if parity == -1 else np.zeros(n, bool)
    a = model.J * model.gamma
    g = model.Gamma * (1 + model.alpha)
    d = model.Gamma * (1 - model.alpha)
    xi = model.J * np.cos(k) - model.h
    amplitude = np.hypot(xi, np.hypot(a, g) * np.sin(k))
    if np.any(amplitude[~special] < 1e-12):
        raise ValueError("Degenerate paired BdG block. Choose parameters away from it.")
    epsilon = 2 * (amplitude + d * np.sin(k))
    epsilon[special] = 2 * xi[special]
    occupied = (epsilon < 0).astype(int)
    corrected_mode = None
    if (-1) ** int(occupied.sum()) != parity:
        corrected_mode = int(np.argmin(abs(epsilon)))
        occupied[corrected_mode] ^= 1
    energy = float(np.dot(epsilon, occupied - 0.5))
    blocked = occupied - occupied[partner]
    paired_factor = 1 - occupied - occupied[partner]
    normal = occupied.astype(float)
    anomalous = np.zeros(n, complex)
    regular = ~special
    normal[regular] = (
        1 + blocked[regular] - paired_factor[regular] * xi[regular] / amplitude[regular]
    ) / 2
    anomalous[regular] = (
        paired_factor[regular] * (-g + 1j * a) * np.sin(k[regular])
        / (2 * amplitude[regular])
    )
    displacement = np.arange(n)[None, :] - np.arange(n)[:, None]
    distances = np.arange(-n + 1, n)
    phases = np.exp(1j * distances[:, None] * k[None, :])
    G = (phases @ normal / n)[displacement + n - 1]
    F = (phases.conj() @ anomalous / n)[displacement + n - 1]
    identity = np.eye(n)
    # Contractions of (c_1,...,c_N,c_1^dagger,...,c_N^dagger).
    contractions = np.block([[F, identity - G.T], [G, -F.conj()]])
    covariance = np.empty((2 * n, 2 * n))
    # w=(c+c^dagger, i(c^dagger-c)); <w_a w_b>=delta_ab+i C_ab.
    covariance[0::2, 0::2] = (-1j * (G - G.T + F - F.conj())).real
    covariance[1::2, 1::2] = (-1j * (G - G.T - F + F.conj())).real
    covariance[0::2, 1::2] = (identity - G - G.T - F - F.conj()).real
    covariance[1::2, 0::2] = (-identity + G + G.T - F - F.conj()).real
    np.testing.assert_allclose(covariance @ covariance, -np.eye(2 * n), atol=2e-10)
    np.testing.assert_allclose(covariance, -covariance.T, atol=2e-10)
    return dict(energy=energy, parity=parity, contractions=contractions,
                covariance=covariance, corrected_mode=corrected_mode)


class GaussianState:
    def __init__(self, model, parity="auto"):
        self.model = model
        sectors = [sector_state(model, p) for p in (1, -1)]
        energies = [sector["energy"] for sector in sectors]
        tie_tolerance = 1e-12 * max(1, abs(energies[0]), abs(energies[1]))
        if parity == "auto":
            # Use a definite even state when roundoff cannot resolve the splitting.
            chosen = 0 if energies[0] <= energies[1] + tie_tolerance else 1
        else:
            chosen = 0 if parity == "even" else 1
        state = sectors[chosen]
        self.C = state["covariance"]
        self.D = state["contractions"]
        self.parity = state["parity"]
        self.metadata = dict(
            N=model.N, alpha=model.alpha, h=model.h, J=model.J,
            gamma=model.gamma, Gamma=model.Gamma, parity=self.parity,
            energy=state["energy"], even_energy=energies[0], odd_energy=energies[1],
            splitting_resolved=abs(energies[0] - energies[1]) > tie_tolerance,
            tie_tolerance=tie_tolerance, parity_selection=parity,
        )
        self.upper = np.triu_indices(model.N, 1)
        self.ring_indices = (
            np.arange(model.N)[:, None] + np.arange(model.N)[None, :]
        ) % model.N

    def sample(self, rng, greedy=False):
        """Sequential Born sampling. Every invocation starts from the same state."""
        conditional = self.C.copy()
        bits = np.empty(self.model.N, dtype=int)
        for site in range(self.model.N):
            mean_z = float(conditional[0, 1])
            if abs(mean_z) > 1 + 1e-9:
                raise ArithmeticError("Invalid Gaussian conditional probability.")
            probability_up = np.clip((1 + mean_z) / 2, 0, 1)
            uniform = 0.5 if greedy else rng.random()
            z = 1 if uniform < probability_up else -1
            bits[site] = (1 - z) // 2
            if site == self.model.N - 1:
                break
            denominator = 1 + z * mean_z
            if denominator <= 0:
                raise ArithmeticError("Selected a zero-probability outcome.")
            first = conditional[2:, 0]
            second = conditional[2:, 1]
            conditional = conditional[2:, 2:] + (z / denominator) * (
                np.outer(second, first) - np.outer(first, second)
            )
        if (-1) ** int(bits.sum()) != self.parity:
            raise ArithmeticError("Sample escaped its physical parity sector.")
        return bits

    def pair_matrix(self, bits):
        """Thouless pairing matrix relative to the occupied reference |bits>."""
        n = self.model.N
        annihilator = np.arange(n) + n * bits
        creator = np.arange(n) + n * (1 - bits)
        empty_metric = self.D[np.ix_(annihilator, creator)]
        pair = self.D[np.ix_(annihilator, annihilator)]
        Z = -solve(empty_metric, pair, assume_a="gen", check_finite=False)
        residual = np.linalg.norm(empty_metric @ Z + pair)
        if residual > 1e-8 * (1 + np.linalg.norm(pair)):
            raise ArithmeticError("Ill-conditioned wavefunction chart. No sample was discarded.")
        return (Z - Z.T) / 2

    def local_statistics(self, bits):
        """Unbiased local Pauli-pair estimators, averaged over all ring origins."""
        n = self.model.N
        Z = self.pair_matrix(bits)
        prefix_parity = 1 - 2 * ((np.cumsum(bits) - bits) % 2)
        ratios = Z[self.upper] * (
            prefix_parity[self.upper[0]] * prefix_parity[self.upper[1]]
        )
        flip = np.zeros((n, n), complex)
        flip[self.upper] = ratios
        flip += flip.T
        z = 1 - 2 * bits
        xx = flip.real + np.eye(n)
        yy = -(z[:, None] * z[None, :]) * flip.real + np.eye(n)
        xy = (-0.5j * (z[:, None] + z[None, :]) * flip).real
        zz = np.outer(z, z)
        matrices = (xx, yy, xy, zz)
        statistics = np.array([
            matrix[np.arange(n)[:, None], self.ring_indices].mean(axis=0)
            for matrix in matrices
        ]).T
        return np.r_[statistics.ravel(), z.mean()]

    def exact_statistics(self):
        """Deterministic Wick/Pfaffian reference; never used to accumulate samples."""
        n = self.model.N
        W = np.eye(2 * n) + 1j * self.C
        factors = np.tile([1, -1j], n)
        AB = factors[:, None] * W * factors[None, :]
        statistics = np.zeros((n, 4))
        statistics[0] = (1, 1, 0, 1)
        mz = float(self.C[0, 1])
        for r in range(1, n // 2 + 1):
            middle = list(range(2, 2 * r))
            lists = ([1, *middle, 2 * r], [0, *middle, 2 * r + 1],
                     [1, *middle, 2 * r + 1], [0, *middle, 2 * r])
            values = [pfaffian(AB[np.ix_(indices, indices)]) for indices in lists]
            zz_connected = np.linalg.det(W[:2, 2 * r:2 * r + 2]).real
            statistics[r] = (
                values[0].real, -values[1].real,
                (0.5j * (values[2] + values[3])).real, zz_connected + mz * mz
            )
            statistics[n - r] = statistics[r]
        return np.r_[statistics.ravel(), mz]


class Probe:
    def __init__(self, n, q_over_pi):
        self.n = n
        self.q_over_pi = np.asarray(q_over_pi)
        self.weights = np.cos(np.pi * self.q_over_pi[:, None] * np.arange(1, n + 1))
        self.local_norm = np.einsum("ij,ij->i", self.weights, self.weights)
        if np.any(self.local_norm < 1e-12):
            raise ValueError("A probe has zero norm.")
        self.kernel = np.column_stack([
            np.sum(self.weights[:, :n-r] * self.weights[:, r:], axis=1)
            for r in range(n)
        ])
        self.kernel[:, 1:] *= 2

    def evaluate(self, statistics):
        correlations = statistics[:-1].reshape(self.n, 4).copy()
        correlations[:, 3] -= statistics[-1] ** 2
        K = self.kernel @ correlations
        xx, yy, xy, zz = K.T
        transverse = (xx + yy + np.hypot(xx - yy, 2 * xy)) / 2
        optimal = np.maximum(transverse, zz)
        diagonal = (xx + yy + zz + 2 * xy) / 3
        return np.column_stack((optimal, xx, yy, xy, zz, diagonal))


OBSERVABLES = ("opt", "x", "y", "xy", "z", "111")


def jackknife(probe, block_means):
    """Equal independent blocks. Bias correction and correlated-q standard errors."""
    block_count = len(block_means)
    total = block_means.sum(axis=0)
    plugin = probe.evaluate(total / block_count)
    leave_one_out = np.array([
        probe.evaluate((total - block) / (block_count - 1)) for block in block_means
    ])
    leave_mean = leave_one_out.mean(axis=0)
    corrected = block_count * plugin - (block_count - 1) * leave_mean
    errors = np.sqrt(
        (block_count - 1) / block_count
        * np.sum((leave_one_out - leave_mean) ** 2, axis=0)
    )
    return corrected, errors, plugin


def simulate(state, probe, samples, blocks, rng):
    if blocks < 10 or samples < 2 * blocks or samples % blocks:
        raise ValueError("Use >=10 equal blocks, >=2 samples/block; samples % blocks=0.")
    block_size = samples // blocks
    block_means = np.empty((blocks, 4 * state.model.N + 1))
    start = time.perf_counter()
    for block in range(blocks):
        accumulated = np.zeros(block_means.shape[1])
        for _ in range(block_size):
            accumulated += state.local_statistics(state.sample(rng))
        block_means[block] = accumulated / block_size
        if (block + 1) % max(1, blocks // 5) == 0:
            print(f"alpha={state.model.alpha:+.2f}: {block+1}/{blocks} blocks, "
                  f"{time.perf_counter()-start:.1f} s", flush=True)
    estimates, errors, plugin = jackknife(probe, block_means)
    return estimates, errors, plugin, block_means, time.perf_counter() - start


def write_results(directory, state, probe, result, samples, seed, spawn_key, exact=None):
    estimates, errors, plugin, blocks, elapsed = result
    tag = f"N{state.model.N}_alpha{state.model.alpha:+.3f}"
    rows = []
    for index, q in enumerate(probe.q_over_pi):
        row = dict(q_over_pi=float(q), local_norm=float(probe.local_norm[index]))
        _, xx, yy, xy, zz, _ = plugin[index]
        transverse = (xx + yy + np.hypot(xx - yy, 2 * xy)) / 2
        angle = 0.5 * np.arctan2(2 * xy, xx - yy)
        row.update(
            n_x=float(np.cos(angle)) if transverse >= zz else 0.0,
            n_y=float(np.sin(angle)) if transverse >= zz else 0.0,
            n_z=0.0 if transverse >= zz else 1.0,
        )
        for column, name in enumerate(OBSERVABLES):
            value = estimates[index, column]
            stderr = errors[index, column]
            if name == "xy":
                row.update(K_xy=float(value), K_xy_se=float(stderr))
                if exact is not None:
                    row["K_xy_exact"] = float(exact[index, column])
                continue
            row.update({
                f"F_{name}": float(value), f"F_{name}_se": float(stderr),
                f"nQFI_{name}": float(value / probe.local_norm[index]),
                f"nQFI_{name}_se": float(stderr / probe.local_norm[index]),
                f"fQ_{name}": float(value / state.model.N),
                f"F_{name}_plugin": float(plugin[index, column]),
            })
            if exact is not None:
                row[f"F_{name}_exact"] = float(exact[index, column])
                row[f"nQFI_{name}_exact"] = float(exact[index, column] / probe.local_norm[index])
        rows.append(row)
    path = directory / f"{tag}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(directory / f"{tag}_blocks.npz",
                        block_means=blocks, q_over_pi=probe.q_over_pi)
    metadata = dict(
        **state.metadata, samples=samples, master_seed=seed, seed_spawn_key=list(spawn_key),
        blocks=len(blocks), seconds=elapsed, method="Exact-state independent Born sampling",
        definitions=dict(QFI="4 Var(G) in the selected pure parity state",
                         nQFI="QFI / sum_j cos(q*j)^2", fQ="QFI/N"),
        errors="One-standard-error equal-block jackknife; pointwise, not simultaneous.",
        estimator="Jackknife bias corrected; uncorrected plugin values are also saved.",
    )
    (directory / f"{tag}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def plot_results(directory, all_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    directory.mkdir(parents=True, exist_ok=True)
    for observable, label, filename in (
        ("F", r"$F_Q$", "QFI_qmc"),
        ("nQFI", r"$\mathrm{nQFI}$", "nQFI_qmc"),
    ):
        fig, axes = plt.subplots(
            1, len(all_rows), figsize=(max(3, 2.4 * len(all_rows)), 2.65),
            squeeze=False, sharex=True, constrained_layout=True,
        )
        for column, (alpha, rows) in enumerate(all_rows):
            axis = axes[0, column]
            q = np.array([row["q_over_pi"] for row in rows])
            values = np.array([row[f"{observable}_opt"] for row in rows])
            errors = np.array([row[f"{observable}_opt_se"] for row in rows])
            axis.plot(q, values, color="#00647D", lw=1, label="Monte Carlo")
            axis.fill_between(q, values-errors, values+errors, color="#00647D", alpha=0.2,
                              label="1 standard error")
            if f"{observable}_opt_exact" in rows[0]:
                axis.plot(q, [row[f"{observable}_opt_exact"] for row in rows],
                          color="#A34830", lw=1, ls="--", label="Exact reference")
            axis.set_ylabel(label)
            axis.set_xlim(0, 1)
            axis.set_title(rf"$\alpha={alpha:+.2f}$")
            axis.set_xlabel(r"$q/\pi$")
        axes[0, 0].legend(fontsize=6)
        fig.savefig(directory / f"{filename}.png", dpi=400)
        plt.close(fig)
    print(f"Figures written to {directory.resolve()}")


def validate():
    """Exhaustive small-state and independent spin-Hamiltonian checks."""
    results = []
    n = 8
    basis = np.arange(1 << n)
    bits = ((basis[:, None] >> np.arange(n)) & 1).astype(int)
    basis_parity = np.prod(1 - 2 * bits, axis=1)
    for alpha, field in ((-0.5, 0.4), (-0.3, 0.4), (0.5, 0.4), (-0.5, 1.3)):
        model = Model(N=n, alpha=alpha, h=field)
        H = np.zeros((1 << n, 1 << n), complex)
        for site in range(n):
            neighbor = (site + 1) % n
            z = 1 - 2 * bits[:, site]
            z_neighbor = 1 - 2 * bits[:, neighbor]
            flipped = basis ^ (1 << site) ^ (1 << neighbor)
            H[flipped, basis] += (
                model.J * (1 + model.gamma) / 2
                - model.J * (1 - model.gamma) * z * z_neighbor / 2
                + 1j * model.Gamma * (z_neighbor + alpha * z)
            )
            H[basis, basis] += field * z
        for parity in ("even", "odd"):
            state = GaussianState(model, parity=parity)
            indices = np.flatnonzero(basis_parity == state.parity)
            energies, vectors = eigh(H[np.ix_(indices, indices)], subset_by_index=[0, 0])
            psi = np.zeros(1 << n, complex)
            psi[indices] = vectors[:, 0]
            np.testing.assert_allclose(state.metadata["energy"], energies[0], atol=1e-10)
            reference_bits = state.sample(np.random.default_rng(0), greedy=True)
            reference_index = int(np.dot(reference_bits, 1 << np.arange(n)))
            chart = state.pair_matrix(reference_bits)
            sign_prefix = np.cumsum(reference_bits) - reference_bits
            max_amplitude_error = 0.0
            average = np.zeros(4 * n + 1)
            for index in indices:
                changed = np.flatnonzero(bits[index] != reference_bits)
                coefficient = pfaffian(chart[np.ix_(changed, changed)])
                coefficient *= (-1) ** int(sign_prefix[changed].sum())
                error = abs(coefficient * psi[reference_index] - psi[index])
                max_amplitude_error = max(max_amplitude_error, error)
                if abs(psi[index]) > 1e-10:
                    average += abs(psi[index]) ** 2 * state.local_statistics(bits[index])
            if max_amplitude_error > 1e-8:
                raise AssertionError(f"Wavefunction amplitudes disagree: {max_amplitude_error}")
            exact = state.exact_statistics()
            np.testing.assert_allclose(average, exact, atol=1e-8)
            probe = Probe(n, [0, 0.13, 0.5, 0.83, 1])
            for q_index, weights in enumerate(probe.weights):
                acted = np.zeros((3, 1 << n), complex)
                for site, weight in enumerate(weights):
                    z = 1 - 2 * bits[:, site]
                    flip = basis ^ (1 << site)
                    acted[0, flip] += weight * psi / 2
                    acted[1, flip] += 0.5j * weight * z * psi
                    acted[2] += 0.5 * weight * z * psi
                means = np.real(acted @ psi.conj())
                K = 4 * ((acted.conj() @ acted.T).real - np.outer(means, means))
                expected = np.array([
                    np.linalg.eigvalsh(K)[-1], K[0, 0], K[1, 1],
                    K[0, 1], K[2, 2], K.sum() / 3
                ])
                np.testing.assert_allclose(probe.evaluate(exact)[q_index], expected, atol=1e-8)
            rng = np.random.default_rng(13727)
            count = np.zeros(1 << n)
            for _ in range(10000):
                sample_index = int(np.dot(state.sample(rng), 1 << np.arange(n)))
                count[sample_index] += 1
            empirical_mz = count @ np.mean(1 - 2 * bits, axis=1) / count.sum()
            expected_mz = abs(psi) ** 2 @ np.mean(1 - 2 * bits, axis=1)
            standard_error = np.sqrt(
                (abs(psi) ** 2 @ (np.mean(1 - 2 * bits, axis=1)-expected_mz)**2) / count.sum()
            )
            if abs(empirical_mz - expected_mz) > 6 * standard_error + 1e-10:
                raise AssertionError("Gaussian measurement sampler failed its moment check.")
            results.append(dict(alpha=alpha, h=field, parity=state.parity,
                                max_amplitude_error=max_amplitude_error,
                                exact_local_statistic_error=float(np.max(abs(average-exact)))))
            print(f"Validated alpha={alpha:+.2f}, h={field}, parity={state.parity}", flush=True)
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--N", type=int, default=32)
    parser.add_argument("--J", type=float, default=1)
    parser.add_argument("--gamma", type=float, default=0.6)
    parser.add_argument("--Gamma", type=float, default=0.6)
    parser.add_argument("--alphas", type=float, nargs="+", default=[-0.5, -0.3, 0.5])
    parser.add_argument("--h", type=float, default=0.4)
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--seed", type=int, default=13727)
    parser.add_argument("--parity", choices=["auto", "even", "odd"], default="auto")
    parser.add_argument("--q-points", type=int, default=257)
    parser.add_argument("--q-over-pi", nargs="+", type=float, default=[])
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--figure-output", type=Path,
        default=Path(r"D:\python-code\python-working\XY-Gamma1\QMC"),
        help="Directory for separate QFI and nQFI figures.",
    )
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    if args.validate:
        validate()
        return
    if args.q_points < 2 or any(not 0 <= q <= 1 for q in args.q_over_pi):
        parser.error("Use q-points >=2 and q-over-pi in [0,1].")
    if args.blocks < 10 or args.samples < 2 * args.blocks or args.samples % args.blocks:
        parser.error("Use >=10 equal blocks and >=2 samples/block.")
    if args.N < 4 or args.N % 2:
        parser.error("N must be an even integer >= 4.")
    args.output.mkdir(parents=True, exist_ok=True)
    q_values = np.unique(np.r_[np.linspace(0, 1, args.q_points),
                               2 * np.arange(args.N // 2 + 1) / args.N, args.q_over_pi])
    probe = Probe(args.N, q_values)
    seed_sequences = np.random.SeedSequence(args.seed).spawn(len(args.alphas))
    all_rows = []
    for alpha, seed in zip(args.alphas, seed_sequences):
        model = Model(args.N, args.J, args.gamma, args.Gamma, alpha, args.h)
        state = GaussianState(model, args.parity)
        print(json.dumps(state.metadata), flush=True)
        result = simulate(state, probe, args.samples, args.blocks, np.random.default_rng(seed))
        exact = probe.evaluate(state.exact_statistics()) if args.reference else None
        rows = write_results(args.output, state, probe, result, args.samples,
                             args.seed, seed.spawn_key, exact)
        all_rows.append((alpha, rows))
        best = max(rows, key=lambda row: row["F_opt"])
        print(f"Sampled-grid maximum: q/pi={best['q_over_pi']:.8f}, "
              f"QFI={best['F_opt']:.5f} +/- {best['F_opt_se']:.5f}, "
              f"nQFI={best['nQFI_opt']:.5f} +/- {best['nQFI_opt_se']:.5f}", flush=True)
    if args.plot:
        plot_results(args.figure_output, all_rows)
    print(f"Results written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
