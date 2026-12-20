"""Client service: one per organization. Holds the private records; they never leave this process.

    python -m services.client --id org0 --config runs/demo/public.json \
        --records runs/demo/org0/records.npz --state runs/demo/org0/state \
        --coordinator http://127.0.0.1:8000 --run run-1

Protocol guarantees (see tests/test_services.py):
  * Persist before send. The private release for a run is written to stable storage before the
    first transmission. Retries and restarts re-send that stored release; noise is never drawn
    twice for the same run, so a run costs exactly one (eps, delta) release.
  * At-least-once delivery. The upload is retried with backoff until it is acknowledged or
    rejected with a non-retryable status. The coordinator's idempotence makes it exactly-once.
  * Monotonic router versions. A fetched router is installed only if its version is higher than
    the installed one, its configuration hash and digest check out, and it lists this client's
    own release. Routing is local and never contacts the coordinator; without a router every
    request goes to the reference model.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from dprouter.privacy import make_release
from dprouter.protocol import (PublicConfig, atomic_write, canonical, check_message,
                               message_router, release_message)

RETRYABLE = "retry"


def http_transport(method: str, url: str, body: dict | None, timeout: float) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:           # the server answered with an error status
        return e.code, json.loads(e.read() or b"{}")


def _crash_point(name: str) -> None:
    """Fault injection for tests: die abruptly at a named point, as a real crash would."""
    if os.environ.get("DPROUTER_CRASH") == name:
        os._exit(17)


class Client:
    def __init__(self, client_id: str, config: PublicConfig, records: Path, state_dir: Path,
                 coordinator: str, transport=http_transport, seed: int | None = None):
        self.id, self.config, self.url, self.transport = client_id, config, coordinator.rstrip("/"), transport
        self.dir = Path(state_dir)
        self.records = Path(records)
        self.seed = seed                          # None: fresh OS entropy (use this outside tests)
        self.centers = np.array(config.centers)
        self.costs = np.array(config.costs)
        self.version, self.router, self.router_msg = 0, None, None
        self.stats = {"attempts": 0, "bytes_out": 0}
        path = self.dir / "router.json"
        if path.exists():                         # survive restarts
            self._install(json.loads(path.read_text()), persist=False)

    # ---- training ------------------------------------------------------------------------
    def release(self, run_id: str) -> dict:
        """Return this client's release message for the run, creating it at most once."""
        path = self.dir / "releases" / f"{run_id}.json"
        if path.exists():
            return json.loads(path.read_text())
        z = np.load(self.records)
        cell, gaps = z["cell"], z["gaps"]
        X = np.zeros((len(cell), len(self.centers)))
        X[np.arange(len(cell)), cell] = 1.0
        rng = np.random.default_rng(self.seed)
        rel = make_release(X, gaps, self.config.eps, self.config.delta, rng, diagonal=True)
        msg = release_message(run_id, self.id, self.config.hash, rel)
        atomic_write(path, canonical(msg))        # durable BEFORE the first transmission
        _crash_point("after_persist")
        return msg

    def submit(self, run_id: str, give_up_after: float = 30.0, timeout: float = 2.0) -> tuple[int | str, dict]:
        """Upload until acknowledged (200) or rejected (4xx). Returns (status, reply)."""
        msg = self.release(run_id)
        data_len = len(json.dumps(msg))
        start, backoff = time.time(), 0.05
        while time.time() - start < give_up_after:
            self.stats["attempts"] += 1
            self.stats["bytes_out"] += data_len
            try:
                code, reply = self.transport("POST", f"{self.url}/runs/{run_id}/releases", msg, timeout)
            except (OSError, TimeoutError):       # lost request, lost reply or coordinator down
                code, reply = RETRYABLE, {}
            if code == 200:
                _crash_point("after_ack")
                return code, reply
            if code != RETRYABLE and 400 <= code < 500:
                return code, reply                # retrying cannot help
            time.sleep(backoff * (1 + random.random()))
            backoff = min(backoff * 2, 1.0)
        return RETRYABLE, {"error": "gave up"}

    # ---- deployment ----------------------------------------------------------------------
    def fetch_router(self, timeout: float = 2.0) -> bool:
        """Install the latest published router if it is newer and valid. True if installed."""
        try:
            code, msg = self.transport("GET", f"{self.url}/router/latest", None, timeout)
        except (OSError, TimeoutError):
            return False
        return code == 200 and self._install(msg, persist=True)

    def _install(self, msg: dict, persist: bool) -> bool:
        if not check_message(msg) or msg["config_hash"] != self.config.hash:
            return False
        if msg["version"] <= self.version:        # never move backwards (monotonic reads)
            return False
        mine = self.dir / "releases" / f"{msg['run_id']}.json"
        if not mine.exists() or json.loads(mine.read_text())["digest"] not in msg["releases"]:
            return False                          # built without this client's release
        if persist:
            atomic_write(self.dir / "router.json", canonical(msg))
        self.version, self.router, self.router_msg = msg["version"], message_router(msg), msg
        return True

    def wait_for_router(self, run_id: str, poll: float = 0.1, give_up_after: float = 30.0) -> str:
        """Poll until the run is published (and installed) or failed. Returns the final status."""
        start = time.time()
        while time.time() - start < give_up_after:
            try:
                code, st = self.transport("GET", f"{self.url}/runs/{run_id}", None, 2.0)
            except (OSError, TimeoutError):
                code, st = RETRYABLE, {}
            if code == 200 and st["status"] == "published":
                if self.version >= st["version"] or self.fetch_router():
                    return "published"
            if code == 200 and st["status"] == "failed":
                return "failed"
            time.sleep(poll)
        return "timeout"

    # ---- serving (purely local) ----------------------------------------------------------
    def route(self, emb: np.ndarray, eta: float) -> np.ndarray:
        """Model index per request: candidate index, or -1 for the reference model."""
        e = np.atleast_2d(emb).astype(np.float64)
        if self.router is None:
            return np.full(len(e), -1)
        cell = ((self.centers ** 2).sum(1)[None, :] - 2 * e @ self.centers.T).argmin(1)
        eligible = self.router.theta[cell] + self.router.rad[cell] <= eta
        choice = np.where(eligible, self.costs[None, :], np.inf).argmin(1)
        choice[~eligible.any(1)] = -1
        return choice

    def model_name(self, choice: int) -> str:
        return self.config.reference if choice < 0 else self.config.models[choice]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--coordinator", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--wait", type=float, default=30.0)
    args = ap.parse_args()
    c = Client(args.id, PublicConfig.load(args.config), args.records, args.state, args.coordinator, seed=args.seed)
    reused = (c.dir / "releases" / f"{args.run}.json").exists()
    code, reply = c.submit(args.run, give_up_after=args.wait)
    final = c.wait_for_router(args.run, give_up_after=args.wait) if code == 200 else "rejected"
    print(json.dumps({"client": args.id, "release": "reused" if reused else "created",
                      "digest": c.release(args.run)["digest"][:12], "upload": code,
                      "result": reply.get("result", reply.get("error")), "attempts": c.stats["attempts"],
                      "run": final, "router_version": c.version}), flush=True)
