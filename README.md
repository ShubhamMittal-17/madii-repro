# Near-Optimal WSN Lifetime Without Learning

Code, data and results for *Near-Optimal WSN Lifetime Without Learning: Bound-Based
Evaluation and Booked-Load Dijkstra* (Shubham Mittal, Aditya Periwal, Naman Kumawat;
NSUT B.Tech IT project, 2026).

We score multi-hop WSN routers against the Chang–Tassiulas maximum-lifetime bound (a linear
program no router can beat), in the setting of MADII (Yang et al., IEEE Internet of Things
Journal 12(23), 2025), with every control bit charged. The headline:

| Router | Lifetime, % of the bound (30 test networks) |
|---|---|
| LP planner (LP re-solved every round; needs a solver) | 96.6 |
| Flow augmentation (Chang & Tassiulas, 2004) | 89.9 |
| **Booked-load Dijkstra (ours, Algorithm 1)** | **89.7** |
| Battery-weighted Dijkstra (no training) | 85.2 |
| Min-energy Dijkstra / Shan et al. tree | about 25 |
| MADII reconstruction (corrected; appendix only) | about 4 |

Full results, robustness, lossy links, Intel Lab traffic and scaling: [RESULTS.md](RESULTS.md).
The manuscript and the response to the review are in [paper/](paper/).

## Booked-load Dijkstra

`predictive.BookedLoadDijkstra` (formerly `LoadAwareDijkstra`; the old name still works).
Each round the sink builds the tree node by node, nearest the sink first. Each node runs
Dijkstra over the cost

```
w(j,k) = [e_tx(j,k) + e_rx] * (E0 / E_j) * (1 + kappa * A_j / r_mean)
```

where `A_j` is the traffic already booked through `j` this round, then books its own traffic
on every relay of its path. A node that already received its route as a relay books its own
traffic along that fixed path. Rates are the packets the sink counts, so no extra bits are
sent; `kappa = 0.5` (chosen on validation networks); `kappa = 0` is battery-weighted Dijkstra.

## Files

**Simulator, bound and routers**

| File | What |
|---|---|
| `env.py` | MADII's world: first-order radio model, Table I parameters, round mechanics, reward (Eq. 8, per-round energy) |
| `policies.py` | Direct, min-energy Dijkstra, battery-weighted Dijkstra, FCM baseline |
| `predictive.py` | `BookedLoadDijkstra`, `LESTDijkstra` (tiered-load ablation), LP planners, EBR-DA and other variants |
| `lp_bound.py`, `lp_oracle.py` | Maximum-lifetime LP and its time-varying oracle (dense) |
| `traffic.py`, `intel.py` | Synthetic scenarios R/N/B/D; Intel Berkeley Lab trace-driven traffic |
| `qnet.py`, `train.py`, `evaluate.py` | MADII reconstruction (Informer encoder, Double DQN) |

**Revision bench** (`revision/`, the results in the paper)

| File | What |
|---|---|
| `revision/model.py` | Deployments (uniform or clustered, sink at centre or corner) and charged control accounting |
| `revision/oracle.py` | Sparse lifetime bound and oracle (doubling search + bisection) |
| `revision/routers.py` | Every router of the paper, with the validation-chosen settings |
| `revision/lossy.py` | Lossy links with ARQ and receiver contention |
| `revision/run.py` | Experiments: `tune`, `tune2`, `main`, `trace`, `lossy`, `kappa`, `grid` |
| `revision/scaling.py` | Single-thread time of one routing decision and one LP solve, n = 50 to 800 |
| `revision/madii_diag.py` | Scores fixed policies with MADII's corrected reward |
| `revision/analyze.py` | Statistics (bootstrap CIs, Wilcoxon + Holm), tables and figures for the paper |
| `results/revision/` | Raw result rows (`*.jsonl`), `summary.json`, `scaling.json` |

**Tests**: `test_revision.py`, `test_load_booking.py`, `test_env.py`.

## Setup

```
python3 -m venv .venv
.venv/bin/pip install numpy scipy matplotlib
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # only for the MADII reconstruction
```

## Reproduce

```
.venv/bin/python test_revision.py && .venv/bin/python test_load_booking.py
sh results/revision/run_all.sh                 # test-phase experiments (several hours on 4 cores)
.venv/bin/python -m revision.madii_diag
.venv/bin/python -m revision.analyze           # tables and figures in paper/body and paper/figs
cd paper && latexmk -pdf ieee_main.tex         # manuscript
```

Validation tuning (already done; settings fixed in `revision/routers.py`):
`.venv/bin/python -m revision.run --exp tune` and `--exp tune2`.

The Intel Lab raw data (`data/intel_lab/data.txt.gz`) is in the repository's `intel_data`
release; the derived traffic matrix used by the experiments is committed.
