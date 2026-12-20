"""System measurements on the real multi-process prototype (1 coordinator + K client processes).

    .venv/bin/python -m experiments.system_bench

Measures upload size, end-to-end training time, coordinator fit time, routing latency, and the
effect of injected message loss on attempts and completion time. Also checks that the router
the clients install equals the single-process reference for the same releases, and reports the
routing quality the deployed clients obtain on held-out requests.
Writes results/system.json.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from dprouter.protocol import PublicConfig, message_release
from dprouter.router import evaluate, fit_partition_router
from experiments.prepare_run import prepare
from services.client import Client
from services.faults import FlakyTransport

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def start_coordinator(out: Path, state: Path) -> tuple[subprocess.Popen, str]:
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "services.coordinator", "--config", str(out / "public.json"),
                             "--state", str(state), "--port", str(port)],
                            cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), stdout=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            get(url + "/health")
            return proc, url
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("coordinator did not start")


def client_processes(out: Path, state: Path, url: str, cfg: PublicConfig, run_id: str) -> list[dict]:
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    procs = [subprocess.Popen([sys.executable, "-m", "services.client", "--id", c, "--config", str(out / "public.json"),
                               "--records", str(out / c / "records.npz"), "--state", str(state / c),
                               "--coordinator", url, "--run", run_id], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, text=True) for c in cfg.clients]
    return [json.loads(p.communicate(timeout=120)[0].strip().splitlines()[-1]) for p in procs]


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="dprouter-bench-"))
    out, state = work / "deploy", work / "state"
    result: dict = {}
    try:
        cfg = prepare(out, k=5, cells=8, eps=4.0)
        proc, url = start_coordinator(out, state / "coordinator")
        try:
            # --- end-to-end training run with separate OS processes ---------------------------
            post(url + "/runs", {"run_id": "run-1", "deadline_s": 120})
            t0 = time.perf_counter()
            reports = client_processes(out, state, url, cfg, "run-1")
            wall = time.perf_counter() - t0
            assert all(r["run"] == "published" and r["router_version"] == 1 for r in reports), reports
            stats = get(url + "/stats")
            result["training"] = {
                "clients": len(cfg.clients), "wall_seconds_incl_process_start": wall,
                "upload_bytes_per_client": stats["bytes_in"] / stats["requests"],
                "coordinator_fit_ms": 1e3 * stats["fit_seconds"][0],
                "records_per_client": [int(len(np.load(out / c / "records.npz")["cell"])) for c in cfg.clients],
                "numbers_per_upload": len(cfg.centers) * (1 + len(cfg.models)),
            }

            # --- equivalence with the single-process reference --------------------------------
            clients = [Client(c, cfg, out / c / "records.npz", state / c, url) for c in cfg.clients]
            msgs = sorted((c.release("run-1") for c in clients), key=lambda m: m["client_id"])
            ref = fit_partition_router([message_release(m) for m in msgs], cfg.prior, cfg.beta)
            result["equivalence"] = {
                "bitwise_equal_theta": all(bool(np.array_equal(c.router.theta, ref.theta)) for c in clients),
                "bitwise_equal_radius": all(bool(np.array_equal(c.router.rad, ref.rad)) for c in clients),
                "installed_versions": [c.version for c in clients]}

            # --- routing: purely local ---------------------------------------------------------
            test = np.load(out / "test.npz")
            emb = test["emb"]
            c0 = clients[0]
            t0 = time.perf_counter()
            for e in emb[:2000]:
                c0.route(e, 0.2)
            per_request = (time.perf_counter() - t0) / 2000
            t0 = time.perf_counter()
            choice = c0.route(emb, 0.2)
            batch = (time.perf_counter() - t0) / len(emb)
            result["routing"] = {"latency_us_single": 1e6 * per_request, "latency_us_batched": 1e6 * batch,
                                 "network_calls_per_request": 0}
            result["deployed_quality"] = {
                f"eta={eta}": evaluate(c0.route(emb, eta), test["gaps"], test["cand_cost"], test["ref_cost"])
                for eta in (0.05, 0.10, 0.15, 0.20)}
            used, counts = np.unique(choice, return_counts=True)
            result["deployed_quality"]["models_used_eta=0.2"] = {c0.model_name(int(u)): int(n) for u, n in zip(used, counts)}

            # --- message loss: attempts and completion time vs loss rate -----------------------
            rows = []
            for i, loss in enumerate((0.0, 0.1, 0.3, 0.5)):
                attempts, times, dups = [], [], 0
                for rep in range(10):
                    run_id = f"loss-{i}-{rep}"
                    post(url + "/runs", {"run_id": run_id, "deadline_s": 120})
                    before = get(url + "/stats")["duplicates"]
                    cs = [Client(c, cfg, out / c / "records.npz", state / f"loss{i}-{rep}" / c, url,
                                 transport=FlakyTransport(loss / 2, loss / 2, 0.0, seed=1000 * i + 10 * rep + j))
                          for j, c in enumerate(cfg.clients)]
                    for c in cs:
                        c.release(run_id)                     # exclude noise generation from the timing
                    t0 = time.perf_counter()
                    threads = [threading.Thread(target=lambda c=c: (c.submit(run_id, give_up_after=60, timeout=1.0),
                                                                    c.wait_for_router(run_id, poll=0.02))) for c in cs]
                    [t.start() for t in threads]
                    [t.join() for t in threads]
                    times.append(time.perf_counter() - t0)
                    attempts += [c.stats["attempts"] for c in cs]
                    dups += get(url + "/stats")["duplicates"] - before
                    assert all(c.version >= 1 and c.router_msg["run_id"] == run_id for c in cs)
                rows.append({"loss_rate": loss, "mean_upload_attempts": float(np.mean(attempts)),
                             "max_upload_attempts": int(np.max(attempts)), "median_completion_s": float(np.median(times)),
                             "duplicates_absorbed": dups, "runs_published": 10})
            result["message_loss"] = rows
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "system.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
