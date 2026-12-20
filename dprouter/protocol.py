"""Wire format and public configuration shared by the client and coordinator services.

Messages are JSON. Python serialises float64 with repr(), which round-trips exactly, so a
release read back by the coordinator is bit-identical to the one the client persisted.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .privacy import Release
from .router import PartitionRouter, Prior


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    """Write-then-rename with fsync: after a crash the file is either absent or complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclass(frozen=True)
class PublicConfig:
    """Everything fixed before private training. All parties must hold the same copy."""
    centers: list            # (L, 768) partition centres
    models: list             # candidate model names, in the order of the gap columns
    reference: str
    costs: list              # (M-1,) fixed candidate costs
    clients: list            # scheduled client ids
    eps: float
    delta: float
    beta: float
    prior_mean: list
    prior_var: list
    prior_resid_var: list

    @property
    def hash(self) -> str:
        return digest(asdict(self))

    @property
    def prior(self) -> Prior:
        return Prior(np.array(self.prior_mean), np.array(self.prior_var), np.array(self.prior_resid_var))

    def save(self, path: Path) -> None:
        atomic_write(path, canonical(asdict(self)))

    @classmethod
    def load(cls, path: Path) -> "PublicConfig":
        return cls(**json.loads(Path(path).read_text()))


def release_message(run_id: str, client_id: str, config_hash: str, r: Release) -> dict:
    """The one message a client sends per training run. `digest` covers every other field."""
    body = {"run_id": run_id, "client_id": client_id, "config_hash": config_hash, "n": int(r.n),
            "sigma_s": float(r.sigma_s), "sigma_z": float(r.sigma_z),
            "counts": np.diag(r.S).tolist(), "Z": r.Z.tolist()}
    return dict(body, digest=digest(body))


def check_message(msg: dict) -> bool:
    body = {k: v for k, v in msg.items() if k != "digest"}
    return msg.get("digest") == digest(body)


def message_release(msg: dict) -> Release:
    return Release(np.diag(np.array(msg["counts"], dtype=float)), np.array(msg["Z"], dtype=float),
                   int(msg["n"]), float(msg["sigma_s"]), float(msg["sigma_z"]))


def router_message(version: int, run_id: str, config_hash: str, release_digests: list[str],
                   router: PartitionRouter) -> dict:
    """An immutable router version: predictor and certificate from the same set of releases."""
    def enc(a: np.ndarray) -> list:
        return [[None if not np.isfinite(v) else float(v) for v in row] for row in a]
    body = {"version": version, "run_id": run_id, "config_hash": config_hash,
            "releases": sorted(release_digests), "theta": enc(router.theta), "radius": enc(router.rad),
            "post_mean": enc(router.post_mean), "post_sd": enc(router.post_sd)}
    return dict(body, digest=digest(body))


def message_router(msg: dict) -> PartitionRouter:
    def dec(rows: list) -> np.ndarray:
        return np.array([[np.inf if v is None else v for v in row] for row in rows], dtype=float)
    rad = dec(msg["radius"])
    return PartitionRouter(dec(msg["theta"]), rad, dec(msg["post_mean"]), dec(msg["post_sd"]),
                           bool(np.isfinite(rad).any()))
