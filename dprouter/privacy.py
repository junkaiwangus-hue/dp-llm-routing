"""Record-level (eps, delta)-DP release of the regression sufficient statistics.

A client holding features X (n x d, rows with ||x||_2 <= 1) and quality gaps Y (n x (M-1),
entries in [-1, 1]) releases noisy versions of S = X^T X and Z = X^T Y in a single shot.

Joint calibration. Replacing one record (x, y) by (x', y') changes
    S by  xx^T - x'x'^T   and   Z by  xy^T - x'y'^T.
With c = <x, x'> and B = M - 1 >= ||y||^2, the squared L2 change of the scaled pair (a*S, Z) is
at most
    a^2 (2 - 2 c^2) + 2 B + 2 |c| B,     |c| <= 1,
because the worst cases for S (x orthogonal to x') and for Z (x' = +-x) cannot occur together.
Maximising over c gives the joint sensitivity below. For a^2 <= B/2 it equals 2*sqrt(B), the
sensitivity of Z alone, so S can be scaled up (its noise scaled down) by a = sqrt(B/2) for free.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def analytic_gaussian_sigma(eps: float, delta: float, sensitivity: float) -> float:
    """Smallest sigma for the Gaussian mechanism (Balle & Wang, ICML 2018). Valid for any eps > 0."""
    def delta_of(sigma: float) -> float:
        r = sensitivity / sigma
        return norm.cdf(r / 2 - eps / r) - np.exp(eps) * norm.cdf(-r / 2 - eps / r)

    lo, hi = 1e-6 * sensitivity, 1e6 * sensitivity
    return float(brentq(lambda s: delta_of(s) - delta, lo, hi, xtol=1e-12, rtol=1e-10))


def joint_sensitivity(n_gaps: int, a: float) -> float:
    """L2 sensitivity of (a * S, Z) under replacement of one record (see module docstring)."""
    b = float(n_gaps)
    c = min(1.0, b / (2 * a * a))
    return float(np.sqrt(a * a * (2 - 2 * c * c) + 2 * b + 2 * c * b))


def default_scale(n_gaps: int) -> float:
    """Largest scale on S that leaves the joint sensitivity equal to that of Z alone."""
    return float(np.sqrt(n_gaps / 2))


@dataclass
class Release:
    """What a client sends: noisy statistics plus the public quantities needed to use them."""
    S: np.ndarray        # (d, d) symmetric
    Z: np.ndarray        # (d, M-1)
    n: int               # public record count
    sigma_s: float       # std of each diagonal entry of the noise on S (off-diagonals: sigma_s / sqrt(2))
    sigma_z: float       # std of each entry of the noise on Z


def symmetric_gaussian(d: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Symmetric noise whose Frobenius norm equals the L2 norm of an N(0, sigma^2 I) vector:
    diagonal entries N(0, sigma^2), off-diagonal entries N(0, sigma^2 / 2)."""
    g = rng.normal(0.0, sigma / np.sqrt(2), (d, d))
    e = np.triu(g, 1)
    e = e + e.T
    e[np.diag_indices(d)] = rng.normal(0.0, sigma, d)
    return e


def make_release(X: np.ndarray, Y: np.ndarray, eps: float, delta: float,
                 rng: np.random.Generator, a: float | None = None,
                 diagonal: bool = False) -> Release:
    """One-shot private release. eps = inf gives the exact (non-private) statistics.

    diagonal=True is for one-hot (partition) features: the off-diagonal entries of S are
    structurally zero, which is public, so only the d cell counts on the diagonal are released.
    The sensitivity bound is unchanged (one record moving between cells changes two counts by 1).
    """
    n, d = X.shape
    S, Z = X.T @ X, X.T @ Y
    if np.isinf(eps):
        return Release(S, Z, n, 0.0, 0.0)
    a = default_scale(Y.shape[1]) if a is None else a
    sigma = analytic_gaussian_sigma(eps, delta, joint_sensitivity(Y.shape[1], a))
    noise_s = np.diag(rng.normal(0.0, sigma, d)) if diagonal else symmetric_gaussian(d, sigma, rng)
    return Release(S + noise_s / a, Z + rng.normal(0.0, sigma, Z.shape), n, sigma / a, sigma)
