"""Single-process simulation of a training run, used for the statistical sweeps.

Clients are simulated in memory: each one computes its own statistics and adds its own noise,
exactly as the client service does. Given identical releases the coordinator service produces
the same router (checked in tests/test_services.py), so these results carry over to the
distributed prototype.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import norm

from .data import FeatureMap, PartitionMap, load_routerbench, make_splits, partition_clients
from .privacy import make_release
from .router import Prior, evaluate, fit_partition_router, fit_router, route

DELTA, BETA = 1e-5, 0.05


@dataclass
class Setup:
    """Everything fixed by public information before private training."""
    X: np.ndarray            # (n, d) features of every request
    cell: np.ndarray         # (n,) cell id (argmax of X; only meaningful for partition features)
    gaps: np.ndarray         # (n, M-1) q_ref - q_m
    cand_cost: np.ndarray    # (n, M-1) realised cost
    ref_cost: np.ndarray     # (n,)
    cost: np.ndarray         # (M-1,) fixed model costs from the development split
    task: np.ndarray
    train: np.ndarray
    dev: np.ndarray
    test: np.ndarray
    partition: bool
    prior: Prior | None
    names: list[str]
    ref_name: str


@lru_cache(maxsize=16)
def setup(feature: str = "partition", size: int = 8, split_seed: int = 0) -> Setup:
    bench = load_routerbench()
    sp = make_splits(bench, seed=split_seed)
    dev = sp["dev"]
    ref = int(bench.quality[dev].mean(0).argmax())
    cand = [m for m in range(len(bench.models)) if m != ref]
    gaps = bench.quality[:, [ref]] - bench.quality[:, cand]
    if feature == "partition":
        fmap = PartitionMap.fit(bench.emb[dev], size, seed=split_seed)
    else:
        fmap = FeatureMap.fit(bench.emb[dev], size)
    X = fmap(bench.emb)
    prior = Prior.from_dev(X[dev], gaps[dev]) if feature == "partition" else None
    return Setup(X, X.argmax(1), gaps, bench.cost[:, cand], bench.cost[:, ref],
                 bench.cost[dev].mean(0)[cand], bench.task, sp["train"], dev, sp["test"],
                 feature == "partition", prior, [bench.models[m] for m in cand], bench.models[ref])


def client_weights(s: Setup, part: np.ndarray) -> np.ndarray:
    """Test-set weights that reproduce one client's task mixture."""
    n_tasks = int(s.task.max()) + 1
    p_client = np.bincount(s.task[s.train[part]], minlength=n_tasks) / len(part)
    p_test = np.bincount(s.task[s.test], minlength=n_tasks) / len(s.test)
    return (p_client / np.maximum(p_test, 1e-12))[s.task[s.test]]


def fit(s: Setup, idx_parts: list[np.ndarray], eps: float, rng: np.random.Generator, beta: float = BETA):
    """One training run: each part is one client's records; returns the fitted router."""
    rel = [make_release(s.X[i], s.gaps[i], eps, DELTA, rng, diagonal=s.partition) for i in idx_parts]
    return fit_partition_router(rel, s.prior, beta) if s.partition else fit_router(rel, 1.0, beta)


RULES = ("mean", "bayes", "credible", "cert")


def decide(s: Setup, router, eta: float, rule: str, beta: float = BETA) -> np.ndarray:
    """Routing decisions on the test split under one selection rule (same releases for all rules)."""
    Xt = s.X[s.test]
    if rule == "mean":
        pred, rad = router.predict(Xt), 0.0
    elif rule == "cert":
        pred, rad = router.predict(Xt), router.radius(Xt)
    elif rule == "scalar":
        pred, rad = router.predict(Xt), router.radius_scalar(Xt)
    elif rule == "bayes":
        pred, rad = router.predict_bayes(Xt), 0.0
    elif rule == "credible":
        pred, rad = router.predict_bayes(Xt), router.credible(Xt, norm.ppf(1 - beta))
    else:
        raise ValueError(rule)
    return route(pred, np.broadcast_to(rad, pred.shape), s.cost, eta)


def score(s: Setup, choice: np.ndarray, weights: np.ndarray | None = None) -> dict:
    t = s.test
    return evaluate(choice, s.gaps[t], s.cand_cost[t], s.ref_cost[t], weights,
                    s.cell[t] if s.partition else None)


def run(s: Setup, regime: str, k: int, eps: float, alpha: float, seed: int,
        etas=(0.05, 0.10), rules=RULES) -> list[dict]:
    """One simulated training run under a training regime; returns one row per (eta, rule).

    regime:
      collab   K clients each release with budget eps; the coordinator sums the K releases.
      central  one trusted curator holds all records and releases once (noise added once).
      local    each client trains alone on its own release; no communication.
    Metrics are averaged over clients, each evaluated on its own task mixture.
    """
    rng = np.random.default_rng([seed, k, int(1000 * min(eps, 1e6)), {"collab": 0, "central": 1, "local": 2}[regime]])
    parts = partition_clients(s.task[s.train], k, alpha, seed=seed)
    weights = [client_weights(s, p) for p in parts]
    if regime == "collab":
        routers = [fit(s, [s.train[p] for p in parts], eps, rng)] * k
    elif regime == "central":
        routers = [fit(s, [s.train], eps, rng)] * k
    elif regime == "local":
        routers = [fit(s, [s.train[p]], eps, rng) for p in parts]
    else:
        raise ValueError(regime)

    rows = []
    for eta in etas:
        for rule in rules:
            cache: dict[int, np.ndarray] = {}
            per_client = []
            for router, w in zip(routers, weights):
                if id(router) not in cache:
                    cache[id(router)] = decide(s, router, eta, rule)
                per_client.append(score(s, cache[id(router)], w))
            row = {key: float(np.mean([m[key] for m in per_client])) for key in per_client[0]}
            if "worst_cell_gap" in row:
                row["worst_cell_gap"] = float(np.max([m["worst_cell_gap"] for m in per_client]))
            row.update(regime=regime, k=k, eps=eps, alpha=alpha, seed=seed, eta=eta, rule=rule,
                       min_client_saving=float(np.min([m["saving"] for m in per_client])))
            rows.append(row)
    return rows
