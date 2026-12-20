"""Single-process feasibility check: how tight is the certificate, and what does it save?

Simulates K clients in memory (each adds its own noise), fits the shared router, and reports
test-set quality gap, cost saving and reference-model usage for three selection rules that use
the SAME private releases: mean-based (no radius), the proposal's scalar radius, and the
direction-aware certificate.

    .venv/bin/python -m experiments.feasibility
"""
from __future__ import annotations

import itertools

import numpy as np

from dprouter.data import FeatureMap, load_routerbench, make_splits, partition_clients
from dprouter.privacy import make_release
from dprouter.router import evaluate, fit_router, route

K, ALPHA, DELTA, BETA, LAM = 5, 0.5, 1e-5, 0.05, 1.0
DIMS = [2, 4, 8, 16, 32]
EPSILONS = [1.0, 2.0, 4.0, 8.0, np.inf]
ETAS = [0.05, 0.10]
SEEDS = range(3)


def main() -> None:
    bench = load_routerbench()
    split = make_splits(bench, seed=0)
    dev, test, train = split["dev"], split["test"], split["train"]

    # Public choices from the development split: reference model and fixed model costs.
    ref = int(bench.quality[dev].mean(0).argmax())
    cand = [m for m in range(len(bench.models)) if m != ref]
    cost = bench.cost[dev].mean(0)
    print(f"n: train={len(train)} dev={len(dev)} test={len(test)};  reference = {bench.models[ref]}")
    order = np.argsort(cost)
    for m in order:
        print(f"  {bench.models[m]:<36} dev cost {cost[m]*1e3:7.3f} m$   mean gap {np.mean(bench.quality[dev][:, ref] - bench.quality[dev][:, m]):+.3f}")

    gaps = bench.quality[:, [ref]] - bench.quality[:, cand]          # (n, M-1) in [-1, 1]
    ccost, rcost = bench.cost[:, cand], bench.cost[:, ref]

    rows = []
    for d in DIMS:
        fmap = FeatureMap.fit(bench.emb[dev], d)
        X = fmap(bench.emb)
        for eps, seed in itertools.product(EPSILONS, SEEDS):
            if np.isinf(eps) and seed > 0:
                continue
            rng = np.random.default_rng(1000 * seed + d)
            parts = partition_clients(bench.task[train], K, ALPHA, seed=seed)
            releases = [make_release(X[train[p]], gaps[train[p]], eps, DELTA, rng) for p in parts]
            router = fit_router(releases, LAM, BETA)
            pred = router.predict(X[test])
            radii = {"mean": 0.0, "scalar": router.radius_scalar(X[test]), "cert": router.radius(X[test])}
            for eta, (rule, rad) in itertools.product(ETAS, radii.items()):
                res = evaluate(route(pred, np.broadcast_to(rad, pred.shape), cost[cand], eta),
                               gaps[test], ccost[test], rcost[test])
                med = float(np.median(rad)) if rule != "mean" else 0.0
                rows.append((d, eps, eta, rule, seed, res["gap"], res["saving"], res["ref_use"], med, router.certified))

    arr = np.array([(r[0], r[1], r[2], r[5], r[6], r[7], r[8], r[9]) for r in rows], dtype=float)
    rules = np.array([r[3] for r in rows])
    print("\n   d    eps   eta  rule     gap   saving  ref_use  med_radius  certified")
    for d, eps, eta, rule in itertools.product(DIMS, EPSILONS, ETAS, ["mean", "scalar", "cert"]):
        sel = (arr[:, 0] == d) & (arr[:, 1] == eps) & (arr[:, 2] == eta) & (rules == rule)
        g, s, u, med, cert = arr[sel][:, 3:].mean(0)
        print(f"{d:4d} {eps:6.1f} {eta:5.2f}  {rule:<6} {g:+.3f}  {s:6.1%}  {u:6.1%}  {med:10.3f}  {cert:.2f}")


if __name__ == "__main__":
    main()
