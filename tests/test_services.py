"""Protocol tests for the distributed prototype: equivalence with the single-process reference,
and correct behaviour under message loss, duplication, delay, restarts and deadlines."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from dprouter.protocol import PublicConfig, message_release, release_message
from dprouter.router import fit_partition_router
from experiments.prepare_run import prepare
from services.client import Client
from services.coordinator import serve
from services.faults import FlakyTransport

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def deployment(tmp_path_factory):
    out = tmp_path_factory.mktemp("deploy")
    return out, prepare(out, k=5, cells=8, eps=4.0)


class Running:
    """A coordinator served from a background thread (same code as the standalone process)."""

    def __init__(self, out: Path, state: Path):
        self.server = serve(out / "public.json", state, 0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def coord(self):
        return self.server.coordinator

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def make_clients(out, cfg, url, state_root, transport=None, **kw):
    kwargs = {} if transport is None else {"transport": transport}
    return [Client(c, cfg, out / c / "records.npz", state_root / c, url, seed=i, **kwargs, **kw)
            for i, c in enumerate(cfg.clients)]


def reference_router(cfg, clients, run_id):
    """Single-process reference: fit directly from the releases the clients persisted."""
    msgs = [json.loads((c.dir / "releases" / f"{run_id}.json").read_text()) for c in clients]
    msgs.sort(key=lambda m: m["client_id"])
    return fit_partition_router([message_release(m) for m in msgs], cfg.prior, cfg.beta)


def assert_same_router(client, ref):
    assert np.array_equal(client.router.theta, ref.theta)       # bit-for-bit
    assert np.array_equal(client.router.rad, ref.rad)


def run_all(clients, run_id, **kw):
    out = [None] * len(clients)

    def work(i):
        code, _ = clients[i].submit(run_id, **kw)
        out[i] = (code, clients[i].wait_for_router(run_id, give_up_after=10) if code == 200 else None)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(clients))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out


def test_matches_single_process_reference(deployment, tmp_path):
    out, cfg = deployment
    srv = Running(out, tmp_path / "coord")
    try:
        srv.coord.open_run("r1", 30)
        clients = make_clients(out, cfg, srv.url, tmp_path)
        assert run_all(clients, "r1") == [(200, "published")] * 5
        ref = reference_router(cfg, clients, "r1")
        for c in clients:
            assert c.version == 1
            assert_same_router(c, ref)
    finally:
        srv.stop()


@pytest.mark.parametrize("seed", range(5))
def test_loss_duplication_and_delay(deployment, tmp_path, seed):
    """Heavy message loss, duplication and delay: still exactly one release per client and the
    same router as the fault-free reference."""
    out, cfg = deployment
    srv = Running(out, tmp_path / "coord")
    try:
        srv.coord.open_run("r1", 60)
        flaky = [FlakyTransport(0.3, 0.3, 0.3, delay=0.02, seed=100 * seed + i) for i in range(5)]
        clients = [Client(c, cfg, out / c / "records.npz", tmp_path / c, srv.url, transport=flaky[i], seed=i)
                   for i, c in enumerate(cfg.clients)]
        assert run_all(clients, "r1", timeout=1.0) == [(200, "published")] * 5
        assert sum(f.counts["drop_request"] + f.counts["drop_reply"] + f.counts["duplicate"] for f in flaky) > 0
        run = srv.coord.runs["r1"]
        assert sorted(run["releases"]) == sorted(cfg.clients) and len(srv.coord.routers) == 1
        ref = reference_router(cfg, clients, "r1")
        for c in clients:
            assert_same_router(c, ref)
    finally:
        srv.stop()


def test_conflicting_release_is_rejected(deployment, tmp_path):
    """A second, different release for the same (run, client) must not replace the first."""
    out, cfg = deployment
    srv = Running(out, tmp_path / "coord")
    try:
        srv.coord.open_run("r1", 30)
        a = Client("org0", cfg, out / "org0" / "records.npz", tmp_path / "a", srv.url, seed=1)
        b = Client("org0", cfg, out / "org0" / "records.npz", tmp_path / "b", srv.url, seed=2)  # fresh noise
        assert a.submit("r1")[0] == 200
        first = srv.coord.runs["r1"]["releases"]["org0"]["digest"]
        assert b.submit("r1")[0] == 409
        assert a.submit("r1")[1]["result"] == "duplicate"
        assert srv.coord.runs["r1"]["releases"]["org0"]["digest"] == first
    finally:
        srv.stop()


def test_configuration_mismatch_and_unknown_client(deployment, tmp_path):
    out, cfg = deployment
    srv = Running(out, tmp_path / "coord")
    try:
        srv.coord.open_run("r1", 30)
        other = PublicConfig(**{**cfg.__dict__, "eps": 8.0})
        bad = Client("org0", other, out / "org0" / "records.npz", tmp_path / "bad", srv.url, seed=0)
        assert bad.submit("r1")[0] == 409
        stranger = Client("mallory", cfg, out / "org0" / "records.npz", tmp_path / "m", srv.url, seed=0)
        assert stranger.submit("r1")[0] == 403
        msg = dict(Client("org1", cfg, out / "org1" / "records.npz", tmp_path / "t", srv.url, seed=0).release("r1"))
        msg["n"] += 1                                             # tampered in transit
        assert srv.coord.submit("r1", msg)[0] == 400
        assert srv.coord.runs["r1"]["releases"] == {}
    finally:
        srv.stop()


def test_deadline_fails_closed(deployment, tmp_path):
    """One client never shows up: nothing is published and clients keep the reference policy."""
    out, cfg = deployment
    srv = Running(out, tmp_path / "coord")
    try:
        srv.coord.open_run("r1", 0.5)
        clients = make_clients(out, cfg, srv.url, tmp_path)
        for c in clients[:4]:
            assert c.submit("r1")[0] == 200
        assert clients[0].wait_for_router("r1", give_up_after=5) == "failed"
        assert clients[4].submit("r1")[0] == 410                 # too late
        assert srv.coord.routers == {} and clients[0].router is None
        emb = np.load(out / "test.npz")["emb"][:50]
        assert (clients[0].route(emb, 0.2) == -1).all()          # reference model for everything
    finally:
        srv.stop()


def test_versions_are_monotonic_across_runs(deployment, tmp_path):
    out, cfg = deployment
    srv = Running(out, tmp_path / "coord")
    try:
        clients = make_clients(out, cfg, srv.url, tmp_path)
        for run_id in ("r1", "r2"):
            srv.coord.open_run(run_id, 30)
            assert run_all(clients, run_id) == [(200, "published")] * 5
        assert [c.version for c in clients] == [2] * 5
        old = srv.coord.routers[1]
        assert clients[0]._install(old, persist=True) is False    # a stale version is ignored
        assert clients[0].version == 2
    finally:
        srv.stop()


def test_coordinator_restart_keeps_acknowledged_releases(deployment, tmp_path):
    out, cfg = deployment
    srv = Running(out, tmp_path / "coord")
    srv.coord.open_run("r1", 60)
    clients = make_clients(out, cfg, srv.url, tmp_path)
    for c in clients[:3]:
        assert c.submit("r1")[0] == 200
    srv.stop()                                                    # coordinator goes down mid-run
    srv = Running(out, tmp_path / "coord")                        # ... and comes back on a new port
    try:
        assert sorted(srv.coord.runs["r1"]["releases"]) == cfg.clients[:3]
        for c in clients:
            c.url = srv.url
        assert run_all(clients, "r1") == [(200, "published")] * 5
        assert srv.coord.stats["duplicates"] == 3                 # the first three re-sent the same release
        ref = reference_router(cfg, clients, "r1")
        for c in clients:
            assert_same_router(c, ref)
    finally:
        srv.stop()


def _client_cmd(out, state, url, cid, crash=None):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    if crash:
        env["DPROUTER_CRASH"] = crash
    cmd = [sys.executable, "-m", "services.client", "--id", cid, "--config", str(out / "public.json"),
           "--records", str(out / cid / "records.npz"), "--state", str(state / cid),
           "--coordinator", url, "--run", "r1", "--wait", "30"]      # no --seed: OS entropy
    return dict(args=cmd, env=env, cwd=ROOT, stdout=subprocess.PIPE, text=True)


def _report(stdout: str) -> dict:
    return json.loads(stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("crash", ["after_persist", "after_ack"])
def test_client_crash_and_restart_reuses_release(deployment, tmp_path, crash):
    """Real OS processes. One client is killed (before sending, or after the ack) and restarted.
    It must re-send the SAME release: fresh noise would spend the privacy budget twice."""
    out, cfg = deployment
    srv = Running(out, tmp_path / "coord")
    try:
        srv.coord.open_run("r1", 60)
        dead = subprocess.run(**_client_cmd(out, tmp_path, srv.url, "org0", crash=crash), timeout=60)
        assert dead.returncode == 17
        saved = json.loads((tmp_path / "org0" / "releases" / "r1.json").read_text())["digest"]
        others = [subprocess.Popen(**_client_cmd(out, tmp_path, srv.url, c)) for c in cfg.clients[1:]]
        again = subprocess.run(**_client_cmd(out, tmp_path, srv.url, "org0"), timeout=60)   # restart
        report = _report(again.stdout)
        assert report["release"] == "reused" and report["digest"] == saved[:12]
        assert report["run"] == "published" and report["router_version"] == 1
        assert srv.coord.runs["r1"]["releases"]["org0"]["digest"] == saved
        for p in others:
            r = _report(p.communicate(timeout=60)[0])
            assert r["upload"] == 200 and r["run"] == "published" and r["router_version"] == 1
    finally:
        srv.stop()
