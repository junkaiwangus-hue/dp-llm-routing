"""Lay out a deployment: one public configuration and one private records file per organization.

    .venv/bin/python -m experiments.prepare_run --out runs/demo --eps 4

Creates
    <out>/public.json            identical copy for every party (hashed to detect mismatches)
    <out>/<client>/records.npz   that organization's private evaluation records
    <out>/test.npz               held-out requests for the routing demonstration
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dprouter.data import PartitionMap, load_routerbench, make_splits, partition_clients
from dprouter.protocol import PublicConfig
from dprouter.router import Prior
from dprouter.sim import BETA, DELTA


def prepare(out: Path, k: int = 5, cells: int = 8, eps: float = 4.0, alpha: float = 0.5, seed: int = 0) -> PublicConfig:
    bench = load_routerbench()
    sp = make_splits(bench, seed=0)
    dev, train, test = sp["dev"], sp["train"], sp["test"]
    ref = int(bench.quality[dev].mean(0).argmax())
    cand = [m for m in range(len(bench.models)) if m != ref]
    gaps = bench.quality[:, [ref]] - bench.quality[:, cand]
    fmap = PartitionMap.fit(bench.emb[dev], cells, seed=0)
    prior = Prior.from_dev(fmap(bench.emb[dev]), gaps[dev])
    clients = [f"org{i}" for i in range(k)]
    config = PublicConfig(
        centers=fmap.centers.tolist(), models=[bench.models[m] for m in cand], reference=bench.models[ref],
        costs=bench.cost[dev].mean(0)[cand].tolist(), clients=clients, eps=eps, delta=DELTA, beta=BETA,
        prior_mean=prior.mean.tolist(), prior_var=prior.var.tolist(), prior_resid_var=prior.resid_var.tolist())
    out.mkdir(parents=True, exist_ok=True)
    config.save(out / "public.json")
    cell = fmap.cell(bench.emb)
    for name, part in zip(clients, partition_clients(bench.task[train], k, alpha, seed=seed)):
        idx = train[part]
        (out / name).mkdir(exist_ok=True)
        np.savez_compressed(out / name / "records.npz", cell=cell[idx], gaps=gaps[idx])
    np.savez_compressed(out / "test.npz", emb=bench.emb[test], gaps=gaps[test],
                        cand_cost=bench.cost[test][:, cand], ref_cost=bench.cost[test][:, ref])
    return config


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--cells", type=int, default=8)
    ap.add_argument("--eps", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = prepare(a.out, a.k, a.cells, a.eps, a.alpha, a.seed)
    print(f"wrote {a.out}  clients={cfg.clients}  eps={cfg.eps}  config {cfg.hash[:12]}")
