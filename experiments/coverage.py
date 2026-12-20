"""Semi-synthetic coverage experiment: the guarantee checked against a known ground truth.

The whole benchmark is treated as the population, so the true cell-conditional mean gaps g are
known exactly. Each trial draws a fresh training set of the usual size from that population
(with replacement), splits it across K clients, runs the private protocol, and records

  * certificate failure: some (cell, model) estimate is outside its radius;
  * constraint violation per selection rule: some cell is routed to a model whose TRUE
    expected gap exceeds eta;
  * expected cost saving of the resulting policy.

The certificate promises a violation probability of at most beta = 0.05.

    .venv/bin/python -m experiments.coverage
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from dprouter.privacy import make_release
from dprouter.router import fit_partition_router, route
from dprouter.sim import BETA, DELTA, setup

OUT = Path(__file__).resolve().parents[1] / "results"
TRIALS = 1000
ETAS = (0.05, 0.10, 0.15, 0.20)


def main() -> None:
    s = setup("partition", 8)
    cells = s.X.shape[1]
    n_pop, n_train = len(s.X), len(s.train)
    truth = (s.X.T @ s.gaps) / s.X.sum(0)[:, None]          # (L, M-1) true cell means
    p_cell = s.X.mean(0)
    ref_cost = float(s.ref_cost.mean())
    rows = []
    for k, eps_list in ((5, (0.5, 1.0, 2.0, 4.0, 8.0, np.inf)), (1, (1.0, 4.0)), (20, (1.0, 4.0))):
        for eps in eps_list:
            rng = np.random.default_rng([k, int(100 * min(eps, 1e4))])
            for trial in range(TRIALS):
                idx = rng.integers(0, n_pop, n_train)
                parts = np.array_split(idx, k)
                rel = [make_release(s.X[p], s.gaps[p], eps, DELTA, rng, diagonal=True) for p in parts]
                r = fit_partition_router(rel, s.prior, BETA)
                cert_fail = bool((np.abs(r.theta - truth) > r.rad).any())
                rules = {"mean": (r.theta, 0.0), "bayes": (r.post_mean, 0.0),
                         "credible": (r.post_mean, norm.ppf(1 - BETA) * r.post_sd), "cert": (r.theta, r.rad)}
                for eta in ETAS:
                    for rule, (pred, rad) in rules.items():
                        choice = route(pred, np.broadcast_to(rad, pred.shape), s.cost, eta)   # one per cell
                        routed = choice >= 0
                        true_gap = np.where(routed, truth[np.arange(cells), np.maximum(choice, 0)], 0.0)
                        cost = np.where(routed, s.cost[np.maximum(choice, 0)], ref_cost)
                        rows.append(dict(k=k, eps=eps, eta=eta, rule=rule, trial=trial, cert_fail=cert_fail,
                                         violation=bool((true_gap > eta).any()),
                                         worst_gap=float(true_gap.max()), avg_gap=float(p_cell @ true_gap),
                                         saving=float(1 - (p_cell @ cost) / ref_cost)))
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "coverage.csv", index=False)
    pd.set_option("display.width", 200)
    print("certificate failure rate (target <= %.2f):" % BETA)
    print(df[df.rule == "cert"].groupby(["k", "eps"]).cert_fail.mean().round(4).unstack("eps").to_string())
    for eta in ETAS:
        g = df[(df.k == 5) & (df.eta == eta)].groupby(["rule", "eps"])
        print(f"\neta={eta}: violation rate / saving (K=5)")
        print(pd.concat({"viol": g.violation.mean().unstack("eps"), "saving": g.saving.mean().unstack("eps")}, axis=1).round(3).to_string())


if __name__ == "__main__":
    main()
