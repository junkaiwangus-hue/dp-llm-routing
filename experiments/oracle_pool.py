"""Distance to the oracle, and the effect of model-pool size (semi-synthetic, truth known).

As in experiments/coverage.py the whole benchmark is the population, so the true cell means g
are known. The ORACLE knows g: in every cell it picks the cheapest candidate with g <= eta, and
otherwise the reference. Its saving is the best any policy can achieve under the same
constraint, cell partition and fixed model costs; `excess` = oracle saving - our saving.

Part A (oracle.csv): full pool of 10 candidates; K in {1, 5, 20}; every privacy budget.
Part B (pool.csv):   pools of 1..10 candidates drawn at random (the reference is always
                     present, so the pool size is M = candidates + 1); K = 5.
Part C (margins.csv): for each cell, the oracle's choice, its margin eta - g, and the median
                     certificate radius of that (cell, model), which explains the excess.

    .venv/bin/python -m experiments.oracle_pool
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dprouter.privacy import make_release
from dprouter.router import Prior, fit_partition_router, route
from dprouter.sim import BETA, DELTA, setup

OUT = Path(__file__).resolve().parents[1] / "results"
ETAS = (0.10, 0.20)
EPS = (0.5, 1.0, 2.0, 4.0, 8.0, np.inf)
TRIALS = 500


def saving_of(choice, p_cell, cost, ref_cost):
    c = np.where(choice >= 0, cost[np.maximum(choice, 0)], ref_cost)
    return float(1 - (p_cell @ c) / ref_cost)


def oracle_choice(truth, cost, eta):
    return route(truth, np.zeros_like(truth), cost, eta)


def main() -> None:
    s = setup("partition", 8)
    cells, m1 = s.X.shape[1], s.gaps.shape[1]
    n_pop, n_train = len(s.X), len(s.train)
    truth = (s.X.T @ s.gaps) / s.X.sum(0)[:, None]
    p_cell = s.X.mean(0)
    ref_cost = float(s.ref_cost.mean())

    def trial(rng, k, eps, cols):
        idx = rng.integers(0, n_pop, n_train)
        rel = [make_release(s.X[p], s.gaps[p][:, cols], eps, DELTA, rng, diagonal=True)
               for p in np.array_split(idx, k)]
        prior = Prior(s.prior.mean[cols], s.prior.var[cols], s.prior.resid_var[cols])
        return fit_partition_router(rel, prior, BETA)

    # ---- Part A: distance to the oracle, full pool -------------------------------------------
    all_cols = np.arange(m1)
    rows, radii = [], []
    for k in (1, 5, 20):
        for eps in EPS:
            rng = np.random.default_rng([1, k, int(100 * min(eps, 1e4))])
            for t in range(TRIALS):
                r = trial(rng, k, eps, all_cols)
                if k == 5 and eps in (4.0, np.inf):
                    radii.append((eps, r.rad))
                for eta in ETAS:
                    ours = saving_of(route(r.theta, r.rad, s.cost, eta), p_cell, s.cost, ref_cost)
                    orc = saving_of(oracle_choice(truth, s.cost, eta), p_cell, s.cost, ref_cost)
                    rows.append(dict(k=k, eps=eps, eta=eta, trial=t, saving=ours, oracle=orc, excess=orc - ours))
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "oracle.csv", index=False)

    # ---- Part C: why the excess arises: margin vs radius ------------------------------------
    rows = []
    for eta in ETAS:
        ch = oracle_choice(truth, s.cost, eta)
        for c in range(cells):
            if ch[c] < 0:
                rows.append(dict(eta=eta, cell=c, share=p_cell[c], oracle_model=s.ref_name, margin=np.nan))
                continue
            row = dict(eta=eta, cell=c, share=p_cell[c], oracle_model=s.names[ch[c]], true_gap=truth[c, ch[c]],
                       margin=eta - truth[c, ch[c]])
            for eps in (4.0, np.inf):
                row[f"median_radius_eps={eps:g}"] = float(np.median([r[c, ch[c]] for e, r in radii if e == eps]))
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "margins.csv", index=False)

    # ---- Part B: model-pool size -------------------------------------------------------------
    rows = []
    for size in (1, 2, 4, 6, 8, 10):
        pool_rng = np.random.default_rng([2, size])          # the same pools for every budget
        pools = [np.sort(pool_rng.choice(m1, size, replace=False)) for _ in range(20 if size < m1 else 1)]
        per_pool = TRIALS // len(pools)
        for eps in (1.0, 2.0, 4.0, 8.0, np.inf):
            rng = np.random.default_rng([3, size, int(100 * min(eps, 1e4))])
            for pid, cols in enumerate(pools):
                cost = s.cost[cols]
                orc = {eta: saving_of(oracle_choice(truth[:, cols], cost, eta), p_cell, cost, ref_cost) for eta in ETAS}
                for t in range(per_pool):
                    r = trial(rng, 5, eps, cols)
                    for eta in ETAS:
                        ch = route(r.theta, r.rad, cost, eta)
                        ours = saving_of(ch, p_cell, cost, ref_cost)
                        viol = bool(((ch >= 0) & (truth[:, cols][np.arange(cells), np.maximum(ch, 0)] > eta)).any())
                        rows.append(dict(candidates=size, eps=eps, eta=eta, pool=pid, trial=t, saving=ours,
                                         oracle=orc[eta], excess=orc[eta] - ours, violation=viol,
                                         median_radius=float(np.median(r.rad))))
    b = pd.DataFrame(rows)
    b.to_csv(OUT / "pool.csv", index=False)

    pd.set_option("display.width", 220)
    print("Part A: saving (ours) by K and eps; oracle in the last column")
    for eta in ETAS:
        d = a[a.eta == eta]
        t = d.groupby(["k", "eps"]).saving.mean().unstack("eps").round(3)
        t["oracle"] = d.oracle.mean().round(3)
        print(f"eta={eta}\n{t.to_string()}")
    print("\nPart C: oracle choices and margins")
    print(pd.read_csv(OUT / "margins.csv").round(3).to_string(index=False))
    print("\nPart B: saving / oracle / median radius by number of candidates (K=5)")
    for eta in ETAS:
        d = b[b.eta == eta]
        t = d.groupby(["candidates", "eps"]).saving.mean().unstack("eps").round(3)
        t["oracle"] = d.groupby("candidates").oracle.mean().round(3)
        print(f"eta={eta}\n{t.to_string()}")
    print("median radius:\n", b.groupby(["candidates", "eps"]).median_radius.mean().unstack("eps").round(3).to_string())
    print("violations:", int(b.violation.sum()), "of", len(b))


if __name__ == "__main__":
    main()
