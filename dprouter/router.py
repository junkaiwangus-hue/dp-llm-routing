"""Coordinator-side fitting and certification, and client-side routing.

All functions here use only the private releases and public information (post-processing), so
they incur no additional privacy loss.

Certificate. Let S, Z be the exact pooled statistics, S~ = S + E_S and Z~ = Z + E_Z the sums of
the K releases, A = S~ + lam*I, theta^ = A^{-1} Z~, and y = X theta + xi with xi mean-zero and
bounded in an interval of length 2 (so 1-sub-Gaussian). Then, exactly,

    A (theta^ - theta) = X^T xi + e_Z - (E_S + lam*I) theta,

so for v = A^{-1} x,

    |x^T (theta^ - theta)| <= ||S^{1/2} v|| * ||P xi|| + ||v|| * (||e_Z|| + (||E_S|| + lam) ||theta||),

where P is the projection onto the column space of X (rank <= d). On an event of probability
>= 1 - beta we have ||E_S|| <= t_S, ||e_Z,m|| <= t_Z and ||P xi_m|| <= t_P for every candidate m,
and ||S^{1/2} v||^2 = v^T (S~ - E_S) v <= v^T S~ v + t_S ||v||^2. ||theta|| is bounded by
||theta^|| + B with B the scalar bound on ||theta^ - theta|| obtained from the same identity,
which requires lambda_min(S~) > t_S (certified conditioning). If that fails the radius is +inf
and every request is sent to the reference model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .privacy import Release


@dataclass
class Router:
    theta: np.ndarray        # (d, M-1) coefficients of the predicted quality gaps
    A_inv: np.ndarray        # (d, d)
    S: np.ndarray            # (d, d) aggregated noisy Gram matrix
    t_s: float
    t_p: float
    noise_coef: np.ndarray   # (M-1,)  t_Z + (t_S + lam) * Theta_m ; +inf if not certified
    scalar_bound: np.ndarray  # (M-1,) B_m, bound on ||theta^_m - theta_m||_2
    certified: bool

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.theta

    def radius(self, X: np.ndarray) -> np.ndarray:
        """Direction-aware radius r_m(x), shape (n, M-1). Valid simultaneously for all x and m."""
        if not self.certified:
            return np.full((len(X), self.theta.shape[1]), np.inf)
        V = X @ self.A_inv
        nv2 = np.einsum("ij,ij->i", V, V)
        quad = np.maximum(np.einsum("ij,jk,ik->i", V, self.S, V), 0.0) + self.t_s * nv2
        return self.t_p * np.sqrt(quad)[:, None] + np.sqrt(nv2)[:, None] * self.noise_coef[None, :]

    def radius_scalar(self, X: np.ndarray) -> np.ndarray:
        """The looser radius ||x||_2 * B_m from the proposal, kept for comparison."""
        return np.linalg.norm(X, axis=1)[:, None] * self.scalar_bound[None, :]


def aggregate(releases: list[Release]) -> tuple[np.ndarray, np.ndarray, int, float, float]:
    """Sum the releases. Summation is commutative, so arrival order does not matter."""
    S = sum(r.S for r in releases)
    Z = sum(r.Z for r in releases)
    n = sum(r.n for r in releases)
    sig_s = float(np.sqrt(sum(r.sigma_s ** 2 for r in releases)))
    sig_z = float(np.sqrt(sum(r.sigma_z ** 2 for r in releases)))
    return S, Z, n, sig_s, sig_z


def fit_router(releases: list[Release], lam: float = 1.0, beta: float = 0.05) -> Router:
    S, Z, n, sig_s, sig_z = aggregate(releases)
    d, m1 = Z.shape
    A = S + lam * np.eye(d)
    evals = np.linalg.eigvalsh(A)
    if evals[0] <= 0:  # noise made A indefinite: fall back to a safe, uncertified ridge fit
        A = A + (1e-6 - evals[0]) * np.eye(d)
        evals = np.linalg.eigvalsh(A)
    A_inv = np.linalg.inv(A)
    theta = A_inv @ Z

    # Failure probability beta split over: one event for E_S, and two per candidate model.
    b = beta / (2 * m1 + 1)
    t_s = sig_s * (np.sqrt(2 * d) + np.sqrt(2 * np.log(2 / b)))
    t_z = sig_z * (np.sqrt(d) + np.sqrt(2 * np.log(1 / b)))
    t = np.log(1 / b)
    t_p = float(np.sqrt(d + 2 * np.sqrt(d * t) + 2 * t))

    margin = evals[0] - lam - t_s          # certified lower bound on lambda_min(S), minus nothing else
    certified = bool(margin > 0)
    norm_theta = np.linalg.norm(theta, axis=0)
    if certified:
        s_op = np.sqrt(max(evals[-1] - lam + t_s, 0.0))       # upper bound on ||S^{1/2}||
        scalar = (s_op * t_p + t_z + (t_s + lam) * norm_theta) / margin
        noise_coef = t_z + (t_s + lam) * (norm_theta + scalar)
    else:
        scalar = np.full(m1, np.inf)
        noise_coef = np.full(m1, np.inf)
    return Router(theta, A_inv, S, float(t_s), t_p, noise_coef, scalar, certified)


# --------------------------------------------------------------------------------------------
# Partition (one-hot) features: the main method.
#
# For cell c and candidate m let n = n_c be the true count, g = g_{c,m} in [-1, 1] the
# cell-conditional mean gap, n~ = n + e_n and Z~ = n g + sum(xi) + e_Z the released values, and
# g^ = Z~ / n~. Then, exactly,
#
#     n~ (g^ - g) = sum(xi) + e_Z - e_n g .
#
# On an event of probability >= 1 - beta (union over all cells and candidates):
#     |e_n| <= t_n,   |e_Z| <= t_z,   |sum(xi)| <= sqrt(2 n log(2/b)) <= sqrt(2 (n~ + t_n) log(2/b)),
# the last by Hoeffding since each xi lies in an interval of length 2. With |g| <= 1,
#     |g^ - g| <= ( sqrt(2 (n~ + t_n) log(2/b)) + t_z + t_n ) / n~ ,
# and with |g| <= |g^| + |g^ - g|, for n~ > t_n,
#     |g^ - g| <= ( sqrt(2 (n~ + t_n) log(2/b)) + t_z + t_n |g^| ) / (n~ - t_n) .
# The radius is the smaller of the two; it is +inf when n~ <= 0.
# The representation space is finite, so this holds simultaneously for every x and m.
# --------------------------------------------------------------------------------------------

@dataclass
class Prior:
    """Gaussian working model, set from the public development split (no privacy cost)."""
    mean: np.ndarray       # (M-1,) prior mean of a cell-conditional gap
    var: np.ndarray        # (M-1,) prior variance across cells
    resid_var: np.ndarray  # (M-1,) within-cell variance of a single observed gap

    @classmethod
    def from_dev(cls, X_dev: np.ndarray, gaps_dev: np.ndarray) -> "Prior":
        n = X_dev.sum(0)
        keep = n > 0
        cell_mean = (X_dev.T @ gaps_dev)[keep] / n[keep, None]
        w = n[keep] / n.sum()
        mean = w @ cell_mean
        var = np.maximum(w @ (cell_mean - mean) ** 2, 1e-4)
        resid = gaps_dev - X_dev[:, keep] @ cell_mean
        return cls(mean, var, np.maximum((resid ** 2).mean(0), 1e-4))


@dataclass
class PartitionRouter:
    theta: np.ndarray        # (L, M-1) plug-in estimates g^ = Z~ / n~
    rad: np.ndarray          # (L, M-1) certificate radius
    post_mean: np.ndarray    # (L, M-1) posterior mean under the Gaussian working model
    post_sd: np.ndarray      # (L, M-1) posterior standard deviation
    certified: bool

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.theta[X.argmax(1)]

    def radius(self, X: np.ndarray) -> np.ndarray:
        return self.rad[X.argmax(1)]

    def predict_bayes(self, X: np.ndarray) -> np.ndarray:
        return self.post_mean[X.argmax(1)]

    def credible(self, X: np.ndarray, z: float) -> np.ndarray:
        """Width of a one-sided posterior credible bound (no simultaneous guarantee)."""
        return z * self.post_sd[X.argmax(1)]


def fit_partition_router(releases: list[Release], prior: Prior, beta: float = 0.05) -> PartitionRouter:
    S, Z, _, sig_n, sig_z = aggregate(releases)
    n_t = np.diag(S).copy()                     # noisy cell counts
    cells, m1 = Z.shape
    b = beta / (cells * (2 * m1 + 1))
    log_term = np.log(2 / b)
    t_n = sig_n * np.sqrt(2 * log_term)
    t_z = sig_z * np.sqrt(2 * log_term)

    safe_n = np.maximum(n_t, 1.0)[:, None]
    theta = np.clip(Z / safe_n, -1.0, 1.0)
    sampling = np.sqrt(2 * np.maximum(n_t + t_n, 0.0) * log_term)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        r1 = (sampling + t_z + t_n) / n_t[:, None]
        r2 = (sampling + t_z + t_n * np.abs(theta)) / (n_t - t_n)[:, None]
    r1 = np.where(n_t[:, None] >= 1.0, r1, np.inf)   # below 1 the plug-in estimate is not Z~/n~
    r2 = np.where(((n_t > t_n) & (n_t >= 1.0))[:, None], r2, np.inf)
    rad = np.minimum(r1, r2)

    # Conjugate Gaussian working model, conditioning on the noisy counts as if exact
    # (the analogue of Bayes-fixedS-fast for a diagonal Gram matrix):
    #   Z~ | g ~ N(n~ g, n~ s^2 + sig_z^2 + sig_n^2 g^2),  g ~ N(mu, tau^2).
    n_pos = np.maximum(n_t, 0.0)[:, None]
    like_var = n_pos * prior.resid_var[None, :] + sig_z ** 2 + sig_n ** 2 * theta ** 2 + 1e-12
    prec = 1.0 / prior.var[None, :] + n_pos ** 2 / like_var
    post_mean = (prior.mean[None, :] / prior.var[None, :] + n_pos * Z / like_var) / prec
    return PartitionRouter(theta, rad, np.clip(post_mean, -1.0, 1.0), np.sqrt(1.0 / prec),
                           bool(np.isfinite(rad).any()))


def route(pred: np.ndarray, radius: np.ndarray, cost: np.ndarray, eta: float) -> np.ndarray:
    """Cheapest candidate with pred + radius <= eta, else the reference.

    pred, radius: (n, M-1) for the candidates; cost: (M-1,) candidate costs, all assumed to be
    compared against the reference cost by the caller. Returns the candidate index, or -1 for
    the reference model.
    """
    eligible = pred + radius <= eta
    masked = np.where(eligible, cost[None, :], np.inf)
    choice = masked.argmin(1)
    choice[~eligible.any(1)] = -1
    return choice


def evaluate(choice: np.ndarray, gaps: np.ndarray, cand_cost: np.ndarray, ref_cost: np.ndarray,
             weights: np.ndarray | None = None, cell: np.ndarray | None = None,
             min_cell: int = 100) -> dict:
    """Realised quality gap and cost of a routing decision on held-out requests.

    gaps: (n, M-1) realised q_ref - q_m; cand_cost: (n, M-1) and ref_cost: (n,) realised USD.
    weights: optional per-request weights (e.g. to emulate one client's task mixture).
    cell: optional cell id per request; adds `worst_cell_gap`, the largest realised mean gap over
    (cell, selected model) groups with at least `min_cell` requests. This is the quantity the
    conditional guarantee is about; `gap` is its average.
    """
    rows = np.arange(len(choice))
    w = np.ones(len(choice)) if weights is None else weights
    use_ref = choice < 0
    gap = np.where(use_ref, 0.0, gaps[rows, np.maximum(choice, 0)])
    cost = np.where(use_ref, ref_cost, cand_cost[rows, np.maximum(choice, 0)])
    out = {"gap": float(np.average(gap, weights=w)), "cost": float(np.average(cost, weights=w)),
           "saving": float(1 - (w * cost).sum() / (w * ref_cost).sum()),
           "ref_use": float(np.average(use_ref, weights=w))}
    if cell is not None:
        worst = 0.0
        key = cell * (gaps.shape[1] + 1) + choice + 1
        for k in np.unique(key[~use_ref]):
            sel = key == k
            if sel.sum() >= min_cell:
                worst = max(worst, float(gap[sel].mean()))
        out["worst_cell_gap"] = worst
    return out
