"""Benchmark preparation: loading, request-level splits, public feature map, client partition.

Everything fitted here (PCA, scaling, reference model, costs) uses only the public development
split, so it consumes no privacy budget.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "routerbench_0shot_w4emb.parquet"
CACHE = ROOT / "data" / "routerbench.npz"


@dataclass
class Benchmark:
    emb: np.ndarray      # (n, 768) unit-norm query embeddings
    quality: np.ndarray  # (n, M) scores in [0, 1]
    cost: np.ndarray     # (n, M) USD
    task: np.ndarray     # (n,) task label id
    group: np.ndarray    # (n,) duplicate-prompt group id
    models: list[str]
    tasks: list[str]


def load_routerbench() -> Benchmark:
    """Load RouterBench with precomputed embeddings; cache a compact copy on first use."""
    if not CACHE.exists():
        import pandas as pd
        import pyarrow.parquet as pq

        names = pq.ParquetFile(RAW).schema_arrow.names
        models = [c for c in names if f"{c}|total_cost" in names]
        cols = ["prompt", "eval_name", "all_mpnet_base_v2_embedding"] + models + [f"{m}|total_cost" for m in models]
        df = pd.read_parquet(RAW, columns=cols)
        tasks, task = np.unique(df["eval_name"].to_numpy(), return_inverse=True)
        digests = [hashlib.sha1(p.strip().encode()).hexdigest() for p in df["prompt"]]
        _, group = np.unique(digests, return_inverse=True)
        np.savez_compressed(
            CACHE,
            emb=np.stack(df["all_mpnet_base_v2_embedding"].to_numpy()).astype(np.float32),
            quality=df[models].to_numpy(np.float64),
            cost=df[[f"{m}|total_cost" for m in models]].to_numpy(np.float64),
            task=task, group=group, models=np.array(models, dtype=str), tasks=np.asarray(tasks, dtype=str),
        )
    z = np.load(CACHE, allow_pickle=False)
    return Benchmark(z["emb"], z["quality"], z["cost"], z["task"], z["group"],
                     [str(m) for m in z["models"]], [str(t) for t in z["tasks"]])


def make_splits(bench: Benchmark, dev_frac=0.15, test_frac=0.20, seed=0) -> dict[str, np.ndarray]:
    """Split by request; duplicate prompts always land in the same split."""
    rng = np.random.default_rng(seed)
    groups = np.unique(bench.group)
    u = rng.random(len(groups))
    label = np.where(u < dev_frac, 0, np.where(u < dev_frac + test_frac, 1, 2))
    per_row = label[np.searchsorted(groups, bench.group)]
    return {"dev": np.flatnonzero(per_row == 0), "test": np.flatnonzero(per_row == 1),
            "train": np.flatnonzero(per_row == 2)}


@dataclass
class FeatureMap:
    """Public feature map x = [w0, sqrt(1 - w0^2) * clip(s * P(e - mu))], so ||x||_2 <= 1.

    The first coordinate is a constant (intercept). Clipping is a per-record operation, so it
    does not affect the sensitivity analysis.
    """
    mean: np.ndarray
    proj: np.ndarray   # (768, d - 1)
    scale: float
    w0: float

    @property
    def d(self) -> int:
        return self.proj.shape[1] + 1

    @classmethod
    def fit(cls, emb_dev: np.ndarray, d: int, w0: float = 2 ** -0.5, q: float = 0.95) -> "FeatureMap":
        mean = emb_dev.mean(0)
        _, _, vt = np.linalg.svd(emb_dev - mean, full_matrices=False)
        proj = vt[: d - 1].T.astype(np.float64)
        norms = np.linalg.norm((emb_dev - mean) @ proj, axis=1)
        scale = 1.0 / np.quantile(norms, q) if d > 1 else 1.0
        return cls(mean.astype(np.float64), proj, float(scale), float(w0))

    def __call__(self, emb: np.ndarray) -> np.ndarray:
        z = (emb.astype(np.float64) - self.mean) @ self.proj * self.scale
        z /= np.maximum(1.0, np.linalg.norm(z, axis=1, keepdims=True))
        x = np.empty((len(z), self.d))
        x[:, 0] = self.w0
        x[:, 1:] = np.sqrt(1.0 - self.w0 ** 2) * z
        return x


@dataclass
class PartitionMap:
    """Public partition of the embedding space: x is the one-hot indicator of the nearest centre.

    Centres are fitted with K-means on the public development split. With one-hot features the
    linear model x^T theta_m is exactly the cell-conditional mean gap, the Gram matrix is the
    diagonal matrix of cell counts, and the representation space is finite (L points).
    """
    centers: np.ndarray   # (L, 768)

    @property
    def d(self) -> int:
        return len(self.centers)

    @classmethod
    def fit(cls, emb_dev: np.ndarray, cells: int, seed: int = 0) -> "PartitionMap":
        from sklearn.cluster import KMeans
        km = KMeans(cells, n_init=4, random_state=seed).fit(emb_dev.astype(np.float64))
        return cls(km.cluster_centers_)

    def cell(self, emb: np.ndarray) -> np.ndarray:
        e = emb.astype(np.float64)
        d2 = (self.centers ** 2).sum(1)[None, :] - 2 * e @ self.centers.T
        return d2.argmin(1)

    def __call__(self, emb: np.ndarray) -> np.ndarray:
        c = self.cell(emb)
        x = np.zeros((len(c), self.d))
        x[np.arange(len(c)), c] = 1.0
        return x


def partition_clients(task: np.ndarray, k: int, alpha: float, seed=0) -> list[np.ndarray]:
    """Dirichlet partition over task labels: smaller alpha means more heterogeneous clients.

    Returns positions into `task` (i.e. into the training split), one array per client.
    alpha = inf gives an IID split.
    """
    rng = np.random.default_rng(seed)
    if np.isinf(alpha):
        return [np.sort(p) for p in np.array_split(rng.permutation(len(task)), k)]
    owner = np.empty(len(task), dtype=int)
    for t in np.unique(task):
        idx = rng.permutation(np.flatnonzero(task == t))
        cuts = (np.cumsum(rng.dirichlet(alpha * np.ones(k)))[:-1] * len(idx)).astype(int)
        for c, part in enumerate(np.split(idx, cuts)):
            owner[part] = c
    return [np.flatnonzero(owner == c) for c in range(k)]
