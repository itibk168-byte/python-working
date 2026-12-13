"""Finite-ring XY–Gamma correlations and fixed-spectral-width QFI."""
from functools import lru_cache
import numpy as np

try:
    from numba import njit
except ImportError:
    njit = None


def pfaffian(matrix):
    """Antisymmetric elimination with partial pivoting."""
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
        x, y = work[i, i + 2:], work[i + 1, i + 2:]
        work[i + 2:, i + 2:] += (np.outer(y, x) - np.outer(x, y)) / pivot
    return result


def _fast_prefix(work):
    """Return all leading principal Pfaffians, or request a pivoted fallback."""
    work = work.copy()
    length = len(work)
    values = np.empty(length // 2)
    prefix = 1.0
    for i in range(0, length, 2):
        pivot = work[i, i + 1]
        if abs(pivot) < 1e-7:
            return values, False
        prefix *= pivot
        values[i // 2] = prefix
        for r in range(i + 2, length):
            x = work[i, r] / pivot
            y = work[i + 1, r] / pivot
            for s in range(r + 1, length):
                work[r, s] += y * work[i, s] - x * work[i + 1, s]
    return values, True


if njit is not None:
    _fast_prefix = njit(cache=True)(_fast_prefix)


def _block_prefix(matrix):
    """Extend a near-singular prefix by pairs before taking its Schur complement."""
    work = matrix.copy()
    values = np.empty(len(work) // 2)
    prefix = 1.0
    start = 0
    while start < len(work):
        stop = start + 2
        pivot = work[start, start + 1]
        values[stop // 2 - 1] = prefix * pivot
        if abs(pivot) < 1e-7:
            while stop < len(work) and abs(pivot) < 1e-7:
                stop += 2
                pivot = pfaffian(work[start:stop, start:stop])
                values[stop // 2 - 1] = prefix * pivot
            if stop < len(work):
                cross = work[start:stop, stop:]
                work[stop:, stop:] += cross.T @ np.linalg.solve(
                    work[start:stop, start:stop], cross
                )
        elif stop < len(work):
            x, y = work[start, stop:], work[start + 1, stop:]
            work[stop:, stop:] += (np.outer(y, x) - np.outer(x, y)) / pivot
        prefix *= pivot
        start = stop
    return values


def _prefix_pfaffians(wick):
    if njit is not None:
        values, ok = _fast_prefix(wick)
        if ok and np.isfinite(values).all() and np.max(np.abs(values)) <= 1.00000001:
            return values
    try:
        values = _block_prefix(wick)
        if np.isfinite(values).all() and np.max(np.abs(values)) <= 1.00000001:
            return values
    except np.linalg.LinAlgError:
        pass
    return np.array([pfaffian(wick[:n, :n]) for n in range(2, len(wick) + 1, 2)])


def _maximum_index(values):
    peak = np.max(values)
    tolerance = 128 * np.finfo(float).eps * max(1., abs(peak))
    return int(np.flatnonzero(values >= peak - tolerance)[0])


class XYGammaQFI:
    """Pure lowest-energy state after imposing the periodic spin-chain parity."""

    def __init__(self, N, J=1.0, gamma=0.6, Gamma=0.6):
        if N < 2 or N % 2:
            raise ValueError("N must be an even integer >= 2.")
        if not np.isfinite([J, gamma, Gamma]).all():
            raise ValueError("Model parameters must be finite.")
        self.N = N
        self.J, self.gamma, self.Gamma = J, gamma, Gamma
        self.q = 2 * np.pi * np.arange(N // 2 + 1) / N
        self.fold = np.minimum(np.arange(N), N - np.arange(N))
        self.momentum = {}
        for parity in (1, -1):
            mode = np.arange(N)
            shift = 0.5 if parity == 1 else 0.0
            k = 2 * np.pi * (mode - N // 2 + shift) / N
            opposite = (-mode - int(2 * shift)) % N
            special = mode == opposite
            sine = np.sin(k)
            sine[special] = 0.0
            self.momentum[parity] = sine, np.cos(k), opposite, special, k[0]

    @property
    @lru_cache(maxsize=12)
    def abs_weights(self):
        # Integer residues keep exact zeros and equal commensurate weights consistent.
        residues = (np.arange(self.N // 2 + 1)[:, None] * np.arange(1, self.N + 1)) % self.N
        residues = np.minimum(residues, self.N - residues)
        weights = np.abs(np.cos(2 * np.pi * residues / self.N))
        if self.N % 4 == 0:
            weights[residues == self.N // 4] = 0.
        return weights

    @property
    @lru_cache(maxsize=12)
    def width(self):
        return self.abs_weights.sum(axis=1)

    @property
    def w2(self):
        w2 = np.full(len(self.q), self.N / 2)
        w2[[0, -1]] = self.N
        return w2

    def _sector(self, a, g, d, h, parity, radius):
        sine, cosine, opposite, special, k0 = self.momentum[parity]
        xi = self.J * cosine - h
        pairing = (-g + 1j * a) * sine
        E = np.hypot(xi, np.abs(pairing))
        epsilon = 2 * (E + d * sine)
        epsilon[special] = 2 * xi[special]
        # Use the empty choice at numerically exact zeros, subject to parity below.
        tolerance = 32 * np.finfo(float).eps * max(1., np.max(np.abs(epsilon)))
        occupied = (epsilon < -tolerance).astype(int)
        if (-1) ** int(occupied.sum()) != parity:
            index = int(np.argmin(np.abs(epsilon)))
            occupied[index] = 1 - occupied[index]
        energy = float(epsilon @ (occupied - 0.5))
        unblocked = 1 - occupied - occupied[opposite]
        imbalance = occupied - occupied[opposite]
        xi_ratio = np.divide(xi, E, out=np.ones_like(xi), where=E > 0)
        n_k = (1 + imbalance - unblocked * xi_ratio) / 2
        p_k = np.divide(unblocked * pairing, 2 * E, out=np.zeros_like(pairing), where=E > 0)
        n_k[special] = occupied[special]
        phase = np.exp(1j * k0 * np.arange(radius + 1))
        G = phase * np.fft.ifft(n_k)[:radius + 1]
        P = phase.conj() * np.fft.fft(p_k)[:radius + 1] / self.N
        fzz0 = 4 * np.sum(n_k * (1 - n_k) + np.abs(p_k)**2)
        return energy, G, P, float(fzz0)

    @staticmethod
    def _transverse(blocks, rotation, radius):
        if radius == 0:
            return np.array([])
        rotated = rotation @ blocks @ rotation.T
        sites, species = divmod(np.arange(1, 2 * radius + 1), 2)
        distances = sites[None, :] - sites[:, None]
        entries = rotated[np.maximum(distances, 0), species[:, None], species[None, :]]
        upper = np.triu(entries, 1)
        return (-1.0) ** np.arange(1, radius + 1) * _prefix_pfaffians(upper - upper.T)

    def correlations(self, alpha, h, r_max=None):
        """Pauli connected correlations in the principal axes, including r=0."""
        if not np.isfinite([alpha, h]).all():
            raise ValueError("alpha and h must be finite.")
        radius = self.N // 2 if r_max is None else r_max
        if not 0 <= radius <= self.N // 2:
            raise ValueError("r_max must lie between 0 and N/2.")
        a = self.J * self.gamma
        g, d = self.Gamma * (1 + alpha), self.Gamma * (1 - alpha)
        even = self._sector(a, g, d, h, +1, radius)
        odd = self._sector(a, g, d, h, -1, radius)
        tolerance = 128 * np.finfo(float).eps * max(1., abs(even[0]), abs(odd[0]))
        parity = 1 if even[0] <= odd[0] + tolerance else -1
        energy, G, P, fzz0 = even if parity == 1 else odd
        blocks = np.empty((len(G), 2, 2))
        blocks[:, 0, 0] = -2 * (G.imag + P.imag)
        blocks[:, 1, 1] = -2 * (G.imag - P.imag)
        blocks[:, 0, 1] = 2 * (G.real + P.real)
        blocks[:, 1, 0] = 2 * (P.real - G.real)
        blocks[0, 0, 1] -= 1
        blocks[0, 1, 0] += 1
        angle = 0.5 * np.arctan2(g, a)
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, s], [-s, c]])
        half = np.empty((len(G), 3))
        half[0] = 1., 1., 1. - (1. - 2 * G[0].real)**2
        half[1:, 0] = self._transverse(blocks, axes, radius)
        half[1:, 1] = self._transverse(blocks, np.array([[-s, c], [-c, -s]]), radius)
        half[1:, 2] = 4 * (np.abs(P[1:])**2 - np.abs(G[1:])**2)
        return half, axes, parity, energy, abs(even[0] - odd[0]), fzz0

    @staticmethod
    def to_lab(components, axes):
        """Rotate (..., x', y', z) into symmetric (..., x, y, z) matrices."""
        components = np.asarray(components)
        result = np.zeros((*components.shape[:-1], 3, 3))
        result[..., :2, :2] = np.einsum("...i,ij,ik->...jk", components[..., :2], axes, axes)
        result[..., 2, 2] = components[..., 2]
        return result

    def spectrum(self, alpha, h):
        """Exact discrete cosine search data for one normalized finite-ring state."""
        half, axes, parity, energy, gap, fzz0 = self.correlations(alpha, h)
        corr = half[self.fold]
        raw = self.w2[:, None] * np.fft.rfft(corr, axis=0).real
        if not np.isfinite(raw).all() or raw.min() < -1e-7 * self.N:
            raise ArithmeticError("Computed QFIM failed positive-semidefinite validation.")
        raw = raw.clip(min=0.)
        if not np.isclose(raw[0, 2], fzz0, rtol=1e-9, atol=1e-8):
            raise ArithmeticError("Uniform longitudinal QFI disagrees with number variance.")
        normalized = raw * (self.N / self.width[:, None])**2
        if normalized.max() > self.N**2 + 1e-7 * self.N:
            raise ArithmeticError("Computed normalized QFI exceeds the total spectral bound.")
        return dict(q=self.q, width=self.width, w2=self.w2, raw=raw.max(axis=1),
                    normalized=normalized.max(axis=1), components_raw=raw,
                    components_normalized=normalized, axes=axes, parity=parity,
                    energy=energy, sector_gap=gap, spin_cov=corr)

    def evaluate(self, alpha, h):
        """Report both maxima and the lab-frame axis of the normalized optimum."""
        data = self.spectrum(alpha, h)
        iq = _maximum_index(data["normalized"])
        ir = _maximum_index(data["raw"])
        axis = _maximum_index(data["components_normalized"][iq])
        direction = np.r_[data["axes"][axis], 0.] if axis < 2 else np.array([0., 0., 1.])
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        return np.array([data["normalized"][iq], self.q[iq] / np.pi, *direction,
                         data["parity"], data["energy"], data["sector_gap"],
                         data["raw"][ir], self.q[ir] / np.pi])
