"""Coordinator service: collects one private release per client and publishes router versions.

    python -m services.coordinator --config runs/demo/public.json --state runs/demo/coordinator --port 8000

Protocol guarantees (see tests/test_services.py):
  * Exactly-once contribution. At most one release is stored per (run, client). A retransmission
    with the same digest is acknowledged again and otherwise ignored (idempotent); a different
    release under the same key is rejected, because two noisy copies of the same data would
    spend the privacy budget twice.
  * Write-ahead acknowledgement. A release is durably stored before it is acknowledged, and all
    state is reloaded on restart, so a coordinator crash loses nothing that was acknowledged.
  * Atomic, all-or-nothing publication. A router version is computed only from the complete set
    of scheduled clients under one configuration; predictor and certificate are published
    together in one immutable, versioned message. If the deadline passes first, the run fails
    closed and nothing is published.

HTTP status codes: 200 accepted or duplicate, 400 malformed, 403 unscheduled client,
404 unknown run, 409 configuration mismatch or conflicting release, 410 run closed.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dprouter.protocol import (PublicConfig, atomic_write, canonical, check_message,
                               message_release, router_message)
from dprouter.router import fit_partition_router

OPEN, PUBLISHED, FAILED = "open", "published", "failed"


class Coordinator:
    """All coordinator state and transitions. One lock serialises every mutation."""

    def __init__(self, config: PublicConfig, state_dir: Path):
        self.config = config
        self.dir = Path(state_dir)
        self.lock = threading.Lock()
        self.runs: dict[str, dict] = {}        # run_id -> {"deadline", "status", "version", "releases"}
        self.routers: dict[int, dict] = {}     # version -> router message
        self.stats = {"requests": 0, "bytes_in": 0, "duplicates": 0, "rejected": 0, "fit_seconds": []}
        self._recover()

    # ---- durable state -------------------------------------------------------------------
    def _recover(self) -> None:
        for path in sorted((self.dir / "routers").glob("v*.json")):
            msg = json.loads(path.read_text())
            self.routers[msg["version"]] = msg
        for run_dir in sorted((self.dir / "runs").glob("*")):
            meta = json.loads((run_dir / "run.json").read_text())
            meta["releases"] = {p.stem: json.loads(p.read_text()) for p in (run_dir / "releases").glob("*.json")}
            self.runs[meta["run_id"]] = meta
            # A crash between writing the router and updating run.json leaves the run "open".
            for version, msg in self.routers.items():
                if msg["run_id"] == meta["run_id"]:
                    meta.update(status=PUBLISHED, version=version)
            if meta["status"] == OPEN:
                self._maybe_publish(meta)

    def _save_run(self, run: dict) -> None:
        meta = {k: v for k, v in run.items() if k != "releases"}
        atomic_write(self.dir / "runs" / run["run_id"] / "run.json", canonical(meta))

    # ---- transitions (call with self.lock held) ------------------------------------------
    def _expire(self, run: dict) -> None:
        if run["status"] == OPEN and time.time() > run["deadline"]:
            run["status"] = FAILED
            self._save_run(run)

    def _maybe_publish(self, run: dict) -> None:
        if run["status"] != OPEN or set(run["releases"]) != set(self.config.clients):
            return
        ordered = [run["releases"][c] for c in sorted(run["releases"])]   # fixed order: deterministic sum
        start = time.perf_counter()
        router = fit_partition_router([message_release(m) for m in ordered], self.config.prior, self.config.beta)
        self.stats["fit_seconds"].append(time.perf_counter() - start)
        version = max(self.routers, default=0) + 1
        msg = router_message(version, run["run_id"], self.config.hash, [m["digest"] for m in ordered], router)
        atomic_write(self.dir / "routers" / f"v{version}.json", canonical(msg))   # the commit point
        self.routers[version] = msg
        run.update(status=PUBLISHED, version=version)
        self._save_run(run)

    # ---- operations ----------------------------------------------------------------------
    def open_run(self, run_id: str, deadline_s: float) -> tuple[int, dict]:
        with self.lock:
            if run_id not in self.runs:
                run = {"run_id": run_id, "deadline": time.time() + deadline_s, "status": OPEN,
                       "version": None, "releases": {}}
                (self.dir / "runs" / run_id / "releases").mkdir(parents=True, exist_ok=True)
                self._save_run(run)
                self.runs[run_id] = run
            return 200, self._status(self.runs[run_id])

    def submit(self, run_id: str, msg: dict) -> tuple[int, dict]:
        with self.lock:
            self.stats["requests"] += 1
            run = self.runs.get(run_id)
            if run is None:
                return 404, {"error": "unknown run"}
            if not check_message(msg) or msg.get("run_id") != run_id:
                self.stats["rejected"] += 1
                return 400, {"error": "malformed release or digest mismatch"}
            client = msg["client_id"]
            if client not in self.config.clients:
                self.stats["rejected"] += 1
                return 403, {"error": "client not scheduled"}
            if msg["config_hash"] != self.config.hash:
                self.stats["rejected"] += 1
                return 409, {"error": "configuration mismatch"}
            stored = run["releases"].get(client)
            if stored is not None:                      # retransmission: idempotent
                if stored["digest"] == msg["digest"]:
                    self.stats["duplicates"] += 1
                    return 200, dict(self._status(run), result="duplicate")
                self.stats["rejected"] += 1
                return 409, {"error": "a different release is already stored for this client and run"}
            self._expire(run)
            if run["status"] != OPEN:
                self.stats["rejected"] += 1
                return 410, {"error": f"run is {run['status']}"}
            atomic_write(self.dir / "runs" / run_id / "releases" / f"{client}.json", canonical(msg))
            run["releases"][client] = msg               # durable before it is acknowledged
            self._maybe_publish(run)
            return 200, dict(self._status(run), result="accepted")

    def status(self, run_id: str) -> tuple[int, dict]:
        with self.lock:
            run = self.runs.get(run_id)
            if run is None:
                return 404, {"error": "unknown run"}
            self._expire(run)
            return 200, self._status(run)

    def router(self, version: int | None) -> tuple[int, dict]:
        with self.lock:
            for run in self.runs.values():
                self._expire(run)
            if not self.routers:
                return 404, {"error": "no router published"}
            version = max(self.routers) if version is None else version
            return (200, self.routers[version]) if version in self.routers else (404, {"error": "unknown version"})

    def _status(self, run: dict) -> dict:
        return {"run_id": run["run_id"], "status": run["status"], "version": run["version"],
                "received": sorted(run["releases"]), "missing": sorted(set(self.config.clients) - set(run["releases"])),
                "seconds_left": max(0.0, run["deadline"] - time.time())}


def make_handler(coord: Coordinator):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the console quiet
            pass

        def _reply(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict | None:
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            coord.stats["bytes_in"] += len(raw)
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return None

        def do_POST(self):
            parts = self.path.strip("/").split("/")
            body = self._body()
            if body is None:
                return self._reply(400, {"error": "invalid JSON"})
            if parts == ["runs"]:
                return self._reply(*coord.open_run(str(body["run_id"]), float(body["deadline_s"])))
            if len(parts) == 3 and parts[0] == "runs" and parts[2] == "releases":
                return self._reply(*coord.submit(parts[1], body))
            self._reply(404, {"error": "not found"})

        def do_GET(self):
            parts = self.path.strip("/").split("/")
            if parts == ["health"]:
                return self._reply(200, {"ok": True, "config_hash": coord.config.hash})
            if parts == ["stats"]:
                return self._reply(200, coord.stats)
            if len(parts) == 2 and parts[0] == "runs":
                return self._reply(*coord.status(parts[1]))
            if len(parts) == 2 and parts[0] == "router":
                return self._reply(*coord.router(None if parts[1] == "latest" else int(parts[1])))
            self._reply(404, {"error": "not found"})

    return Handler


def serve(config_path: Path, state_dir: Path, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    coord = Coordinator(PublicConfig.load(config_path), state_dir)
    server = ThreadingHTTPServer((host, port), make_handler(coord))
    server.coordinator = coord
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    srv = serve(args.config, args.state, args.port)
    print(f"coordinator listening on http://127.0.0.1:{args.port}  (config {srv.coordinator.config.hash[:12]})", flush=True)
    srv.serve_forever()
