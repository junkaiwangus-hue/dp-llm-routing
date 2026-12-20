"""Checks of the privacy calibration and of certificate coverage on synthetic data."""
import numpy as np
import pytest

from dprouter.privacy import (analytic_gaussian_sigma, default_scale, joint_sensitivity,
                              make_release, symmetric_gaussian)
from dprouter.router import Prior, fit_partition_router, fit_router


def test_analytic_gaussian_matches_definition():
    from scipy.stats import norm
    for eps, delta, sens in [(0.5, 1e-5, 1.0), (1.0, 1e-6, 6.3), (8.0, 1e-5, 2.0)]:
        sigma = analytic_gaussian_sigma(eps, delta, sens)
        r = sens / sigma
        achieved = norm.cdf(r / 2 - eps / r) - np.exp(eps) * norm.cdf(-r / 2 - eps / r)
        assert achieved == pytest.approx(delta, rel=1e-6)
        if eps <= 1:  # never worse than the classical calibration, where that one applies
            assert sigma <= sens * np.sqrt(2 * np.log(1.25 / delta)) / eps


@pytest.mark.parametrize("m1", [1, 3, 10])
@pytest.mark.parametrize("a", [0.5, 1.0, None, 4.0])
def test_joint_sensitivity_is_an_upper_bound(m1, a):
    """Random and adversarial neighbouring records never exceed the claimed joint sensitivity."""
    a = default_scale(m1) if a is None else a
    bound = joint_sensitivity(m1, a)
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(4000):
        d = int(rng.integers(1, 6))
        x, x2 = rng.normal(size=d), rng.normal(size=d)
        x /= np.linalg.norm(x)
        x2 /= np.linalg.norm(x2)
        if trial % 4 == 0:
            x2 = x.copy()
        elif trial % 4 == 1:  # interpolate towards x to probe intermediate inner products
            x2 = x + rng.uniform(0, 2) * x2
            x2 /= np.linalg.norm(x2)
        y = rng.choice([-1.0, 1.0], m1)
        y2 = -y if trial % 2 == 0 else rng.uniform(-1, 1, m1)
        ds = np.outer(x, x) - np.outer(x2, x2)
        dz = np.outer(x, y) - np.outer(x2, y2)
        worst = max(worst, np.sqrt(a * a * (ds ** 2).sum() + (dz ** 2).sum()))
    assert worst <= bound + 1e-9
    assert worst >= 0.9 * bound  # and the bound is not grossly loose


def test_default_scale_is_free():
    for m1 in [2, 5, 10]:
        assert joint_sensitivity(m1, default_scale(m1)) == pytest.approx(2 * np.sqrt(m1))


def test_symmetric_noise_operator_norm_bound():
    """The tail bound used for ||E_S|| in the certificate holds empirically."""
    rng = np.random.default_rng(1)
    d, sigma, b = 12, 1.0, 0.05
    bound = sigma * (np.sqrt(2 * d) + np.sqrt(2 * np.log(2 / b)))
    norms = [np.linalg.norm(symmetric_gaussian(d, sigma, rng), 2) for _ in range(2000)]
    assert np.mean(np.array(norms) > bound) <= b


def _synthetic_partition(rng, cells, m1, n):
    g = rng.uniform(-0.3, 0.6, (cells, m1))
    c = rng.integers(0, cells, n)
    X = np.zeros((n, cells))
    X[np.arange(n), c] = 1.0
    p_plus = (1 + g[c]) / 2                       # y in {-1, +1} with mean g
    Y = np.where(rng.random((n, m1)) < p_plus, 1.0, -1.0)
    return g, X, Y


@pytest.mark.parametrize("eps", [1.0, 4.0, np.inf])
def test_partition_certificate_coverage(eps):
    """Over repeated data and noise, all (cell, model) errors are inside the radius together."""
    rng = np.random.default_rng(2)
    cells, m1, n, k, beta = 6, 4, 6000, 3, 0.1
    failures, trials = 0, 300
    for _ in range(trials):
        g, X, Y = _synthetic_partition(rng, cells, m1, n)
        parts = np.array_split(rng.permutation(n), k)
        rel = [make_release(X[p], Y[p], eps, 1e-5, rng, diagonal=True) for p in parts]
        prior = Prior(np.zeros(m1), np.ones(m1), np.ones(m1))
        r = fit_partition_router(rel, prior, beta)
        failures += bool((np.abs(r.theta - g) > r.rad).any())
    assert failures / trials <= beta


@pytest.mark.parametrize("eps", [4.0, np.inf])
def test_linear_certificate_coverage(eps):
    rng = np.random.default_rng(3)
    d, m1, n, k, beta = 4, 3, 20000, 2, 0.1
    failures, trials = 0, 150
    Xq = rng.normal(size=(200, d))
    Xq /= np.linalg.norm(Xq, axis=1, keepdims=True)
    for _ in range(trials):
        theta = rng.uniform(-0.4, 0.4, (d, m1))
        X = rng.normal(size=(n, d))
        X /= np.maximum(1.0, np.linalg.norm(X, axis=1, keepdims=True)) * 1.0
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        mean = np.clip(X @ theta, -1, 1)
        Y = np.where(rng.random((n, m1)) < (1 + mean) / 2, 1.0, -1.0)
        parts = np.array_split(rng.permutation(n), k)
        rel = [make_release(X[p], Y[p], eps, 1e-5, rng) for p in parts]
        r = fit_router(rel, lam=1.0, beta=beta)
        err = np.abs(Xq @ (r.theta - theta))
        failures += bool((err > r.radius(Xq)).any() or (err > r.radius_scalar(Xq)).any())
    assert failures / trials <= beta
