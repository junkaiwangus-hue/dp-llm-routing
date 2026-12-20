"""Quality-cost frontiers on held-out requests: ours vs the non-private federated K-means router.

Ours traces a frontier by sweeping the tolerance eta; the baseline by sweeping its trade-off
weight lambda. Both use K = 5 clients, the same Dirichlet partition and the same test split.
Writes results/frontier.csv.

    .venv/bin/python -m experiments.frontier
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dprouter.baselines import fit_fed_kmeans, frontier
from dprouter.data import load_routerbench, partition_clients
from dprouter.sim import decide, fit, setup

OUT = Path(__file__).resolve().parents[1] / "results"
K, ALPHA, SEEDS = 5, 0.5, range(10)
ETAS = np.round(np.concatenate([np.arange(0.0, 0.30, 0.01), np.arange(0.30, 0.61, 0.05)]), 3)


def main() -> None:
    s = setup("partition", 8)
    bench = load_routerbench()
    tr, te = s.train, s.test
    ref = bench.models.index(s.ref_name)
    q_ref = bench.quality[te, ref]
    rows = []
    for seed in SEEDS:
        parts = partition_clients(s.task[tr], K, ALPHA, seed=seed)
        g, q, c = fit_fed_kmeans(bench.emb[tr], bench.quality[tr], bench.cost[tr], parts, seed=seed)
        for cost, qual in frontier(g, q, c, bench.emb[te], bench.quality[te], bench.cost[te]):
            rows.append(dict(method="fed-kmeans (non-private)", seed=seed, cost=cost, quality=qual, knob=np.nan))
        for eps in (1.0, 4.0, np.inf):
            rng = np.random.default_rng([seed, int(100 * min(eps, 1e4))])
            router = fit(s, [tr[p] for p in parts], eps, rng)
            for rule in ("mean", "cert"):
                for eta in ETAS:
                    choice = decide(s, router, float(eta), rule)
                    use_ref = choice < 0
                    idx = np.arange(len(choice))
                    cost = np.where(use_ref, s.ref_cost[te], s.cand_cost[te][idx, np.maximum(choice, 0)]).mean()
                    qual = (q_ref - np.where(use_ref, 0.0, s.gaps[te][idx, np.maximum(choice, 0)])).mean()
                    label = "eps=inf" if np.isinf(eps) else f"eps={eps:g}"
                    rows.append(dict(method=f"ours {rule} ({label})", seed=seed, cost=cost, quality=qual, knob=eta))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "frontier.csv", index=False)
    # Quality at matched cost budgets (fraction of the reference model's cost), best point under each budget.
    ref_cost, budgets = s.ref_cost[te].mean(), (0.1, 0.25, 0.5, 0.75, 1.0)
    table = {}
    for method, d in df.groupby("method"):
        table[method] = [np.mean([dd[dd.cost <= b * ref_cost + 1e-12].quality.max() for _, dd in d.groupby("seed")])
                         for b in budgets]
    print(f"reference: cost {ref_cost*1e3:.3f} m$, quality {q_ref.mean():.3f}")
    print(pd.DataFrame(table, index=[f"<= {int(100*b)}% cost" for b in budgets]).T.round(3).to_string())


if __name__ == "__main__":
    main()
