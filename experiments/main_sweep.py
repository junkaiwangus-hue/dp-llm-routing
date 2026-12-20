"""Main statistical sweeps (single-process simulation). Writes CSV files to results/.

    .venv/bin/python -m experiments.main_sweep            # all sweeps
    .venv/bin/python -m experiments.main_sweep privacy    # one sweep
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dprouter.sim import run, setup

OUT = Path(__file__).resolve().parents[1] / "results"
SEEDS = range(20)
EPS = [0.5, 1.0, 2.0, 4.0, 8.0, np.inf]
ETAS = (0.05, 0.10, 0.15, 0.20)
K, ALPHA, CELLS = 5, 0.5, 8


def privacy() -> pd.DataFrame:
    """Privacy budget sweep: collaborative vs local vs centralized DP, all selection rules."""
    s = setup("partition", CELLS)
    rows = []
    for regime in ("collab", "central", "local"):
        for eps in EPS:
            for seed in SEEDS:
                rows += run(s, regime, K, eps, ALPHA, seed, ETAS)
    return pd.DataFrame(rows)


def fragmentation() -> pd.DataFrame:
    """Same N training records split across K separately privatized releases."""
    s = setup("partition", CELLS)
    rows = []
    for k in (1, 2, 5, 10, 20, 50):
        for eps in (1.0, 2.0, 4.0, 8.0):
            for seed in SEEDS:
                for regime in ("collab", "local"):
                    rows += run(s, regime, k, eps, ALPHA, seed, ETAS)
    return pd.DataFrame(rows)


def heterogeneity() -> pd.DataFrame:
    s = setup("partition", CELLS)
    rows = []
    for alpha in (0.1, 0.5, 2.0, np.inf):
        for eps in (2.0, 8.0):
            for seed in SEEDS:
                for regime in ("collab", "local"):
                    rows += run(s, regime, K, eps, alpha, seed, ETAS)
    return pd.DataFrame(rows)


def features() -> pd.DataFrame:
    """Feature-map ablation: partition sizes vs PCA dimensions (baseline)."""
    rows = []
    for feature, sizes, rules in (("partition", (4, 8, 16, 32, 64), ("mean", "bayes", "credible", "cert")),
                                  ("pca", (2, 4, 8, 16, 32), ("mean", "scalar", "cert"))):
        for size in sizes:
            s = setup(feature, size)
            for eps in EPS:
                for seed in SEEDS:
                    for r in run(s, "collab", K, eps, ALPHA, seed, ETAS, rules):
                        rows.append(dict(r, feature=feature, size=size))
    return pd.DataFrame(rows)


def fixed_policies() -> pd.DataFrame:
    """Always route to one model: the non-adaptive baselines."""
    s = setup("partition", CELLS)
    t = s.test
    rows = [dict(policy=s.ref_name, gap=0.0, saving=0.0)]
    for j, name in enumerate(s.names):
        rows.append(dict(policy=name, gap=float(s.gaps[t][:, j].mean()),
                         saving=float(1 - s.cand_cost[t][:, j].sum() / s.ref_cost[t].sum())))
    return pd.DataFrame(rows)


SWEEPS = {"privacy": privacy, "fragmentation": fragmentation, "heterogeneity": heterogeneity,
          "features": features, "fixed_policies": fixed_policies}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or SWEEPS:
        df = SWEEPS[name]()
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} rows -> results/{name}.csv")
