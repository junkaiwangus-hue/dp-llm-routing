"""Non-private federated K-means router (Askin et al., "Federate the Router", NeurIPS 2026).

Re-implemented in NumPy / scikit-learn from the authors' public code
(external/federated_llm_routers/routerbench/fl_kmeans_router.py, build_federated_kmeans_router)
with their default cluster counts. Feedback is matched to ours: every training request has the
complete score vector, and the same 768-d embeddings are used.

  1. Each client runs K-means (K_local) on its own embeddings and sends centroids and sizes.
  2. The server runs size-weighted K-means (K_global) over all local centroids.
  3. Each client assigns its records to the global centroids and sends per-cluster, per-model
     sums of quality and cost; the server averages them.
  4. Routing picks argmax_m  quality[c, m] - lambda * cost[c, m]; sweeping lambda traces the
     quality-cost frontier.

There is no formal privacy mechanism and no quality constraint in this baseline.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

LAMBDA_GRID = np.concatenate([[0.0], np.geomspace(1e-2, 1e7, 100)])


def fit_fed_kmeans(emb: np.ndarray, quality: np.ndarray, cost: np.ndarray, parts: list[np.ndarray],
                   k_local: int = 15, k_global: int = 20, seed: int = 0):
    """emb/quality/cost are the training arrays; parts are per-client row positions."""
    centers, weights = [], []
    for i, p in enumerate(parts):
        km = KMeans(min(k_local, len(p)), n_init=3, max_iter=30, random_state=seed + i).fit(emb[p])
        counts = np.bincount(km.labels_, minlength=km.n_clusters)
        centers.append(km.cluster_centers_[counts > 0])
        weights.append(counts[counts > 0])
    centers, weights = np.vstack(centers), np.concatenate(weights).astype(float)
    glob = KMeans(min(k_global, len(centers)), n_init=3, max_iter=30, random_state=seed).fit(centers, sample_weight=weights)
    g = glob.cluster_centers_
    q_sum, c_sum, n = np.zeros((len(g), quality.shape[1])), np.zeros((len(g), quality.shape[1])), np.zeros(len(g))
    for p in parts:                                   # step 3: one more round of client statistics
        a = assign(emb[p], g)
        np.add.at(q_sum, a, quality[p])
        np.add.at(c_sum, a, cost[p])
        np.add.at(n, a, 1.0)
    safe = np.maximum(n, 1.0)[:, None]
    q = np.where(n[:, None] > 0, q_sum / safe, 0.0)       # authors' fallbacks for empty clusters
    c = np.where(n[:, None] > 0, c_sum / safe, 1e6)
    return g, q, c


def assign(emb: np.ndarray, centers: np.ndarray) -> np.ndarray:
    e = emb.astype(np.float64)
    return ((centers ** 2).sum(1)[None, :] - 2 * e @ centers.T).argmin(1)


def frontier(centers, q, c, emb_test, quality_test, cost_test, lambdas=LAMBDA_GRID) -> np.ndarray:
    """Realised (mean cost, mean quality) on test requests for each lambda."""
    a = assign(emb_test, centers)
    rows = np.arange(len(a))
    pts = []
    for lam in lambdas:
        choice = (q - lam * c).argmax(1)[a]
        pts.append((cost_test[rows, choice].mean(), quality_test[rows, choice].mean()))
    return np.array(pts)
