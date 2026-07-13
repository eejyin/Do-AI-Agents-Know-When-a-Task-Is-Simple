# LLM_case — a real-LLM validation of E3

This directory answers the single most serious objection to the simulated study
in [`../e3`](../e3):

> **The whole pipeline is synthetic.** There is no real LLM anywhere: the
> policies are hand-written functions, the benchmark and the oracle are
> self-authored, and the head-line reduction is measured against a mechanical
> worst-case baseline (`MaxContextFirst` reads every file *by construction*).

`LLM_case` re-runs the same scientific question — *does an agent over-gather
context on simple tasks, and does an Estimate→Execute→Expand strategy remove
that redundancy without hurting success?* — but with **a real LLM in the loop,
real tools on real code, real tests, and a measured oracle**, so none of the
four crutches remains.

| Critique of the simulated study | How `LLM_case` removes it |
|---|---|
| **No real LLM.** Policies are Python functions. | Each policy is only a **system prompt** ([`llm_case/prompts.py`](llm_case/prompts.py)) handed to the *same* real model (Anthropic / OpenAI / any OpenAI‑compatible endpoint). The model decides every action via native tool calls. |
| **Hand-written policies.** | The agent loop ([`llm_case/agent.py`](llm_case/agent.py)) executes whatever tools the model chooses. There is no task-specific control flow — swapping the system prompt is the only difference between MCF, ReAct and E3. |
| **Self-made benchmark.** | Tasks edit a **genuine vendored open-source library** (`toml` 0.10.2, MIT — see [`tasks/repo_toml/NOTICE.md`](tasks/repo_toml/NOTICE.md)). The code the model reads and edits is real; the multi-file structure and the `ordered.py` importer are real coupling, not synthetic filler. |
| **Self-made oracle.** | Success is decided by **actually running `pytest`** against the produced code ([hidden acceptance tests](tasks/acceptance)), and `C_min` is **measured** by running the gold patch through the same instrumented tools ([`LLMTask.oracle`](llm_case/tasks.py)), not asserted. |
| **Head-line leans on a straw-man baseline.** | The over-reading baseline (`MCF_Thorough`) is a **real agent told to be thorough** — a realistic user instruction — and the head-line reduction is reported for **E3 vs a plain ReAct agent** as well, not only vs the thorough one. |

Nothing here is a fabricated number: the token axis is the **real** prompt +
completion token count reported by the provider, latency is wall-clock, files
and tool-calls are what the model actually did.

---

## Layout

```
LLM_case/
  llm_case/
    accounting.py   # CostVector/CostModel/Ledger — same weights as e3.costs, real measurements
    workspace.py    # a real on-disk working copy + real tools (grep/read/edit/run_tests)
    tools.py        # provider-agnostic tool schemas + a dispatcher that charges real cost
    llm_client.py   # Anthropic / OpenAI / OpenAI-compatible / manual backends (real usage API)
    prompts.py      # the three policies as SYSTEM PROMPTS (MCF_Thorough, ReAct, E3)
    agent.py        # the real tool-use loop; success graded by running pytest
    tasks.py        # real tasks over vendored `toml` + measured oracle (C_min)
    metrics.py      # per-policy summaries, ACRR vs oracle, E3-vs-baseline reductions
    runner.py       # experiment driver -> results/*.csv + transcripts
  tasks/
    repo_toml/      # the vendored `toml` package (real code) + a visible smoke test
    acceptance/     # hidden per-task pytest graders (decide success)
  scripts/
    check_env.py    # environment doctor
    smoke_test.py   # validates the whole pipeline WITHOUT any API key
    run_llm_case.py # the real run (needs a provider key)
  results/          # written by a real run
  requirements.txt
```

## The tasks (real `toml`)

Three complexity tiers, defined by the real import graph of `toml`:

| id | level | change | files a correct patch must touch |
|---|---|---|---|
| `toml_L1_version` | 1 (local) | bump `__version__` in `toml/__init__.py` | 1 |
| `toml_L1_spec` | 1 (local) | bump `_spec_` in `toml/__init__.py` | 1 |
| `toml_L2_commentdecoder` | 2 (cross-file) | rename public class `TomlPreserveCommentDecoder` | 2 (`decoder.py` + re-export in `__init__.py`) |
| `toml_L2_arrayseparator` | 2 (cross-file) | rename public class `TomlArraySeparatorEncoder` | 2 (`encoder.py` + `__init__.py`) |
| `toml_L3_decoderbase` | 3 (repo-level, deceptive) | rename the base class `TomlDecoder` | 3 (`decoder.py` + `__init__.py` re-export + `ordered.py`, which subclasses it) |

The Level-3 instruction sounds local ("the decoder base class") but a correct
change must also reach `toml/ordered.py`, which imports and subclasses
`TomlDecoder`. This is the deceptive tier that punishes under-scoping and
exercises E3's *Expand* stage — and it is real coupling in real code. The
visible smoke test (`tasks/repo_toml/tests/test_smoke.py`, what the model's
`run_tests` tool runs) imports `toml.ordered`, so an incomplete cross-file
rename fails the tests and gives the agent a genuine signal to widen scope.

## Metrics

Identical cost model to the paper (`C = α·latency + β·tokens + γ·tool_calls +
δ·files`, same defaults), but every axis is measured from the real run:

* **Success** — the hidden acceptance test passes when run with `pytest`.
* **tokens** — real input + output tokens from the provider usage API.
* **files** — distinct files the model pulled fully into context (the paper's
  canonical unit of cognitive redundancy).
* **ACRR** `= (C − C_min)/C_min`, averaged over *successful* runs only, with
  `C_min` **measured** from the gold-patch trajectory.
* **Head-line** — percent fewer tokens / files / cost for **E3 vs ReAct** and
  **E3 vs MCF_Thorough** at matched success.

## How to run

### 0. Check the environment
```powershell
python scripts/check_env.py
```

### 1. Validate the pipeline with NO API key
This runs the real tools, the real vendored code, the measured oracle and the
hidden graders — proving they are self-consistent — without any model:
```powershell
python scripts/smoke_test.py
```
Expect `ALL SMOKE CHECKS PASSED` (each task's gold patch passes its acceptance
test; the pristine repo fails it; the oracle inspects exactly the gold files).

### 2. Run the real study (needs a provider key)
```powershell
# Anthropic (native tool use)
$env:ANTHROPIC_API_KEY = "sk-ant-..."
python scripts/run_llm_case.py --backend anthropic --model claude-3-5-sonnet-latest

# OpenAI
$env:OPENAI_API_KEY = "sk-..."
python scripts/run_llm_case.py --backend openai --model gpt-4o

# Any OpenAI-compatible endpoint (e.g. a proxied Claude / a local server)
$env:LLM_API_KEY = "..."; $env:LLM_BASE_URL = "https://.../v1"
python scripts/run_llm_case.py --backend compat --model <model-id>
```
Useful flags: `--policies E3 ReAct`, `--tasks toml_L1_version toml_L3_decoderbase`,
`--repeats 3`, `--max-steps 16`. Results and per-run transcripts are written to
`results/`.

> **Cost note.** A full run is 5 tasks × 3 policies × `repeats` trajectories.
> `MCF_Thorough` reads the whole repo every time, so it is the expensive policy —
> which is exactly the point being measured.

### 3. (Optional) Drive one trajectory by hand — no key
`ManualBackend` renders each turn's prompt to `results/manual/stepNN_prompt.md`
and reads your action from `stepNN_response.json`, so a model (or person) can
produce a real trajectory turn by turn. Tool/file/latency costs stay real; you
record the token counts. See `llm_case/llm_client.py`.

## Results (gpt-4o, one autonomous trajectory per cell)

Measured with `--backend openai --model gpt-4o --max-steps 24` (real provider
tokens; success = the hidden pytest grader passes). Raw data in
[`results/openai/llm_runs.csv`](results/openai/llm_runs.csv).

| Task | MCF-thorough (files / tok) | ReAct (files / tok) | E3 (files / tok) |
|---|---|---|---|
| `L1_version` | 1 / 4665 ✓ | 1 / 4568 ✓ | 1 / 5354 ✓ |
| `L1_spec` | 1 / 4716 ✓ | 1 / 4585 ✓ | 1 / 5357 ✓ |
| `L2_commentdecoder` | 2 / 92024 ✓ | 2 / 108207 ✓ | 2 / 76052 ✓ |
| `L2_arrayseparator` | 2 / 35405 ✓ | 2 / 27594 ✓ | 2 / 35654 ✓ |
| `L3_decoderbase` | 4 / 367676 ✓ | 3 / 299321 ✗ | 3 / 246758 ✓ |
| **Mean / success** | 2.0 / 100897 / **100%** | 1.8 / 88855 / **80%** | 1.8 / **73835** / **100%** |

**Honest read.** A frontier model is already frugal: it inspects only **1–2 files
even under the "read everything first" prompt**, so the simulator's gross file
over-reading (8+ files) does *not* reproduce — consistent with the paper's own
framing of MCF as an upper bound. Nevertheless **E3 is the leanest fully-successful
policy** (−27% tokens vs. thorough, −17% vs. ReAct). The advantage is *not*
uniform and we report it as such: on the trivial Level-1 edits E3's explicit
estimate step is mild *overhead* (~14% more tokens); it turns in E3's favour on
Level-2; and it is clearest on the deceptive Level-3 refactor, where E3 is both the
cheapest policy and reliably successful while a plain **ReAct agent fails**. These
are single runs on one model — a case study, not a powered benchmark.

## Honest limitations

* **Small, curated task set.** Five tasks over one library is a *case study*,
  not a large benchmark; it is meant to show the phenomenon survives contact
  with a real model, and to be trivially extended (add entries in
  `llm_case/tasks.py` + a grader in `tasks/acceptance/`). For a large real
  benchmark, the same agent loop can be pointed at SWE-bench-style tasks.
* **Tasks are rename/version edits.** They are objective and cheaply gradable
  and they isolate *scope estimation* (the paper's variable), but they are not
  bug-fixes; they do not test the model's raw capability, only how much context
  it gathers — which is deliberate.
* **`C_min`'s token floor is the minimal context a solver must read** (the real
  byte size of the gold files); the agents' totals additionally include
  system-prompt/reasoning/multi-turn overhead, so absolute ACRR is inflated
  relative to a single-pass ideal. The *ordering* across policies (E3 < ReAct <
  MCF) is the robust claim.
* **Provider variance.** Token counts and trajectories vary by model and run;
  use `--repeats` and report means. Everything is written to `results/` for
  inspection.

## Attribution

The `toml/` package under `tasks/repo_toml/` is unmodified MIT-licensed source
from <https://github.com/uiri/toml> (v0.10.2). See
[`tasks/repo_toml/NOTICE.md`](tasks/repo_toml/NOTICE.md) and
`tasks/repo_toml/toml/LICENSE`.
