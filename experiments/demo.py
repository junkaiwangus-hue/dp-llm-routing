"""Live demonstration with real OS processes: 1 coordinator + 5 client processes over HTTP.

    .venv/bin/python -m experiments.demo            # press Enter between steps
    .venv/bin/python -m experiments.demo --auto     # no pauses

Steps
  1. Start the coordinator and open training run "run-1".
  2. Four organizations upload. The fifth (org0) crashes after persisting its release, before
     sending it. The coordinator keeps waiting: nothing is published from a partial set.
  3. org0 restarts and re-sends the SAME release (same digest; no new noise is drawn).
     The coordinator publishes router version 1; every client installs it.
  4. org0 re-sends once more: acknowledged as a duplicate, nothing changes.
  5. Routing is local: the coordinator is shut down and clients still route requests.
  6. Run "run-2" misses a client: the deadline passes, nothing is published, clients keep v1.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from experiments.prepare_run import prepare
from experiments.system_bench import ROOT, get, post, start_coordinator
from services.client import Client

AUTO = False


def step(title: str) -> None:
    print(f"\n\033[1m=== {title} ===\033[0m", flush=True)
    if not AUTO:
        input("    (Enter to continue) ")


def client_cmd(out: Path, state: Path, url: str, cid: str, run: str, crash: str | None = None, wait: float = 20):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    if crash:
        env["DPROUTER_CRASH"] = crash
    return dict(args=[sys.executable, "-m", "services.client", "--id", cid, "--config", str(out / "public.json"),
                      "--records", str(out / cid / "records.npz"), "--state", str(state / cid),
                      "--coordinator", url, "--run", run, "--wait", str(wait)],
                env=env, cwd=ROOT, stdout=subprocess.PIPE, text=True)


def show(label: str, obj) -> None:
    print(f"    {label}: {json.dumps(obj)}", flush=True)


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="dprouter-demo-"))
    out, state = work / "deploy", work / "state"
    cfg = prepare(out, k=5, cells=8, eps=4.0)
    print(f"Deployment in {work}\n  clients {cfg.clients}, eps = {cfg.eps}, public config hash {cfg.hash[:12]}")
    proc = None
    try:
        step("1. Start coordinator, open run-1 (deadline 120 s)")
        proc, url = start_coordinator(out, state / "coordinator")
        show("coordinator", get(url + "/health"))
        post(url + "/runs", {"run_id": "run-1", "deadline_s": 120})

        step("2. org1..org4 upload; org0 CRASHES after persisting its release, before sending")
        others = [subprocess.Popen(**client_cmd(out, state, url, c, "run-1")) for c in cfg.clients[1:]]
        dead = subprocess.run(**client_cmd(out, state, url, "org0", "run-1", crash="after_persist"))
        saved = json.loads((state / "org0" / "releases" / "run-1.json").read_text())["digest"]
        print(f"    org0 exited with code {dead.returncode}; release on its disk has digest {saved[:12]}")
        time.sleep(1.0)
        st = get(url + "/runs/run-1")
        show("coordinator status", {k: st[k] for k in ("status", "version", "received", "missing")})
        print("    -> still open: no router is published from 4 of 5 releases")

        step("3. org0 restarts and re-sends the SAME release")
        again = subprocess.run(**client_cmd(out, state, url, "org0", "run-1"))
        show("org0", json.loads(again.stdout.strip().splitlines()[-1]))
        for p in others:
            show("client", json.loads(p.communicate(timeout=60)[0].strip().splitlines()[-1]))
        st = get(url + "/runs/run-1")
        show("coordinator status", {k: st[k] for k in ("status", "version", "received", "missing")})
        stored = json.loads((state / "coordinator" / "runs" / "run-1" / "releases" / "org0.json").read_text())["digest"]
        print(f"    digest stored at coordinator {stored[:12]} == digest persisted before the crash: {stored == saved}")

        step("4. org0 re-sends again (retransmission): idempotent")
        c0 = Client("org0", cfg, out / "org0" / "records.npz", state / "org0", url)
        code, reply = c0.submit("run-1")
        show("reply", {"http": code, "result": reply.get("result"), "version": reply.get("version")})
        show("coordinator counters", {k: v for k, v in get(url + "/stats").items() if k in ("requests", "duplicates", "rejected")})

        step("5. Shut the coordinator down; clients keep routing locally")
        proc.terminate()
        proc.wait(timeout=10)
        proc = None
        test = np.load(out / "test.npz")
        for eta in (0.10, 0.20):
            choice = c0.route(test["emb"], eta)
            rows = np.arange(len(choice))
            cost = np.where(choice < 0, test["ref_cost"], test["cand_cost"][rows, np.maximum(choice, 0)])
            gap = np.where(choice < 0, 0.0, test["gaps"][rows, np.maximum(choice, 0)])
            used, n = np.unique(choice, return_counts=True)
            print(f"    eta = {eta:.2f}: cost saving {1 - cost.sum() / test['ref_cost'].sum():.1%}, "
                  f"realised quality gap {gap.mean():+.3f}, models: "
                  + ", ".join(f"{c0.model_name(int(u)).split('/')[-1]} x{k}" for u, k in zip(used, n)))
        t0 = time.perf_counter()
        for e in test["emb"][:1000]:
            c0.route(e, 0.2)
        print(f"    routing latency {1e6 * (time.perf_counter() - t0) / 1000:.1f} microseconds per request, 0 network calls")

        step("6. Coordinator restarts (state recovered); run-2 misses org4 -> fails closed")
        proc, url = start_coordinator(out, state / "coordinator")
        show("recovered run-1", {k: get(url + "/runs/run-1")[k] for k in ("status", "version")})
        post(url + "/runs", {"run_id": "run-2", "deadline_s": 3})
        procs = [subprocess.Popen(**client_cmd(out, state, url, c, "run-2", wait=10)) for c in cfg.clients[:4]]
        for p in procs:
            show("client", json.loads(p.communicate(timeout=60)[0].strip().splitlines()[-1]))
        st = get(url + "/runs/run-2")
        show("coordinator status", {k: st[k] for k in ("status", "version", "received", "missing")})
        print("    -> no version 2; every client still serves version 1")
    finally:
        if proc is not None:
            proc.terminate()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true")
    AUTO = ap.parse_args().auto
    main()
