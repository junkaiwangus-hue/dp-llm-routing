# Differentially Private Distributed Learning for Quality-Constrained Multi-LLM Routing

TCSS 558 final project. K organizations each hold private LLM evaluation records. Each sends one
differentially private summary to a coordinator; the coordinator publishes a shared router with a
quality certificate; every organization then routes requests locally.

## Layout

| Path | Contents |
|---|---|
| `dprouter/data.py` | RouterBench loading, request-level splits, public feature maps (partition, PCA), client partition |
| `dprouter/privacy.py` | Analytic Gaussian mechanism, joint sensitivity of (XᵀX, XᵀY), one-shot release |
| `dprouter/router.py` | Aggregation, estimators, certificates, routing rule, evaluation |
| `dprouter/protocol.py` | Public configuration, message formats, digests, atomic file writes |
| `dprouter/baselines.py` | Non-private federated K-means router (re-implementation of Askin et al.) |
| `dprouter/sim.py` | Single-process simulation of a training run (collaborative, centralized, local) |
| `services/coordinator.py` | Coordinator HTTP service |
| `services/client.py` | Client service (private records stay in this process) |
| `services/faults.py` | Message loss / duplication / delay injection |
| `experiments/` | `prepare_run`, `main_sweep`, `coverage`, `frontier`, `oracle_pool`, `system_bench`, `plots`, `demo`, `feasibility` |
| `tests/` | Privacy calibration, certificate coverage, protocol and fault-injection tests |
| `external/` | Reference repository (Federate the Router) that bundles the benchmark data; not our code |

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy pandas pyarrow scikit-learn matplotlib pytest
cat external/federated_llm_routers/data/chunks/routerbench_0shot_w4emb.parquet.part0* > data/routerbench_0shot_w4emb.parquet
```

## Run

```bash
.venv/bin/python -m pytest tests -q                 # 33 tests
.venv/bin/python -m experiments.main_sweep          # statistical sweeps -> results/*.csv
.venv/bin/python -m experiments.coverage            # guarantee vs known ground truth -> results/coverage.csv
.venv/bin/python -m experiments.frontier            # vs federated K-means baseline -> results/frontier.csv
.venv/bin/python -m experiments.oracle_pool         # distance to oracle, model-pool size -> oracle.csv, pool.csv
.venv/bin/python -m experiments.system_bench        # real multi-process prototype -> results/system.json
.venv/bin/python -m experiments.plots               # figures -> results/figures/
.venv/bin/python -m experiments.demo                # live demonstration (add --auto to skip pauses)
```

Key numbers are collected in `results/RESULTS.md`.

Manual deployment (one terminal per process):

```bash
.venv/bin/python -m experiments.prepare_run --out runs/demo --eps 4
.venv/bin/python -m services.coordinator --config runs/demo/public.json --state runs/demo/coordinator --port 8000
curl -s -X POST localhost:8000/runs -d '{"run_id":"run-1","deadline_s":300}'
.venv/bin/python -m services.client --id org0 --config runs/demo/public.json --records runs/demo/org0/records.npz --state runs/demo/org0/state --coordinator http://127.0.0.1:8000 --run run-1
```
