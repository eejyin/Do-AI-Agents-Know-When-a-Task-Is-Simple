# E3 + MSE-Bench

Reference implementation and benchmark for the paper

> **Do AI Agents Know When a Task Is Simple? Toward Complexity-Aware Reasoning and Execution**
> Junjie Yin, Xinyu Feng.

The project studies a simple but under-explored question: before an LLM agent
starts reasoning and calling tools, can it estimate *how much* effort a task
actually needs, and stop over-inspecting a codebase it has already understood?

It contains two things:

1. **E3** — a task-aware execution framework: **E**stimate an initial operating
   point, **E**xecute the minimum viable path, and **E**xpand scope only when
   verification fails. See [`e3/`](e3).
2. **MSE-Bench** (Minimum-Sufficient-Execution benchmark) — a deterministic,
   fully offline benchmark of Level-1/2/3 code-editing tasks (including the
   motivating *Gmail-icon replacement* case) with a per-task **oracle** that
   defines the minimum-sufficient cost `C_min`. See [`e3/benchmark.py`](e3/benchmark.py).

No model API or network access is required: the agent workspace is a
cost-instrumented simulation, so every policy is equally *capable* of the
underlying edit and differs only in how much context it gathers and how it
allocates effort. This isolates the phenomenon under study — cognitive and
execution redundancy — from raw model capability.

## Layout

```
code/
  e3/
    costs.py         # CostVector, CostModel, Ledger (+ per-action cost traces)
    environment.py   # cost-instrumented mock repository + tools
    tasks.py         # Task schema + oracle (minimum-sufficient) trajectory
    benchmark.py     # MSE-Bench: Gmail case + L1/2/3 generators (+ paraphrase=True)
    estimator.py     # the Estimate stage (task-state estimator)
    policies.py      # Max-Context-First, Fixed ReAct, Adaptive Retrieval, E3 (+ ablations)
    analysis.py      # trajectory traces, phase attribution, estimator calibration/accuracy
    metrics.py       # ACRR (success-only) + summaries + cost-weight sensitivity
    runner.py        # experiment driver
  scripts/
    run_experiments.py    # -> results/*.csv (main, ablation, paraphrase, weight sweep)
    make_figures.py       # -> figs/{Fig1,Fig2,Fig3,Fig5,Fig6,grabs}.pdf
    power_flow_analogy.py # -> results/power_flow.csv, figs/Fig4.pdf
  tests/test_e3.py
  results/               # generated CSVs
```

The figure scripts write straight into the manuscript's own `figs/` folder (the
directory next to `main.tex`), so regenerating never drifts from what the paper
compiles; they fall back to `../figs` when the code is used standalone.

## Quickstart

```powershell
python -m pip install -r requirements.txt
python scripts/run_experiments.py       # writes results/*.csv and prints tables
python scripts/power_flow_analogy.py    # writes results/power_flow.csv + Fig4
python scripts/make_figures.py          # writes the paper figures
python tests/test_e3.py                 # self-contained checks
```

Everything is deterministic given `--seed` (default `20260712`) and the
`CostModel` weights.

## Metrics

* **Cost** `C = alpha*latency + beta*tokens + gamma*tool_calls + delta*files`.
* **ACRR** (Agent Cognitive Redundancy Ratio) `= (C_actual - C_min) / C_min`.
  `C_min` is the oracle (minimum-sufficient) cost for that task.

> **Note.** ACRR is now aggregated over *successful* runs only (a cheap failure
> is not an efficiency); this removes the spurious negative Level-3 value Fixed
> ReAct previously produced and raises its overall ACRR from 0.85 to 1.29.

## Headline result (121 tasks, default seed)

| Policy | Success | Mean cost `C` | Mean ACRR | Files/ task |
|---|---|---|---|---|
| Max-Context-First | 100.0% | 122.9 | 12.90 | 8.46 |
| Fixed ReAct | 66.9% | 17.2 | 1.29† | 0.00 |
| Adaptive Retrieval | 100.0% | 22.1 | 1.21 | 1.99 |
| **E3 (ours)** | **100.0%** | **18.6** | **0.55** | **0.66** |

† over the 81 tasks it solves. E3 matches the fully-successful baselines while
cutting mean cost by ~85% vs Max-Context-First and ~16% vs the **strong adaptive**
Adaptive Retrieval baseline (not just an over-cautious straw man), with ~91% fewer
tokens and ~92% fewer fully-inspected files than MCF. On the motivating Gmail
case, Max-Context-First incurs an ACRR of 10.1 (≈1000% redundancy); E3 brings it
to 0.59.

## Robustness checks (new)

* **Held-out wording.** Re-running on `build_benchmark(paraphrase=True)` (every
  instruction paraphrased with vocabulary disjoint from the estimator's keyword
  lists) drops estimator accuracy from 85.1% to 66.9%, yet **E3 stays at 100%
  success** and mean cost rises only 8.7% (18.6 -> 20.2) — the Expand stage, not
  keyword matching, is what guarantees success.
* **Cost-weight sensitivity.** Over 4000 random weightings `(alpha,beta,gamma,
  delta)` (including `delta=0`), **E3 is the cheapest 100%-success policy in
  99.8%** of them; it is cheaper than MCF in 100% and than Adaptive Retrieval in
  99.8%. See `results/weight_sensitivity.csv` and `results/paraphrase_robustness.csv`.
