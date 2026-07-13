"""Self-contained tests for the E3 framework and MSE-Bench.

Runnable either with ``pytest`` or directly::

    python tests/test_e3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from e3 import (
    CostModel,
    CostVector,
    E3Agent,
    FixedReActAgent,
    MaxContextFirstAgent,
    AdaptiveRetrievalAgent,
    OracleAgent,
    TaskStateEstimator,
    build_benchmark,
    estimator_accuracy,
    gmail_icon_task,
    run_policies,
    summarize_by_level,
    weight_sensitivity,
)
from e3.environment import Environment


MODEL = CostModel()
TASKS = build_benchmark(n_per_level=20, seed=1)


def _success_rate(policy):
    return sum(policy.run(t).success for t in TASKS) / len(TASKS)


def test_costvector_addition():
    a = CostVector(latency=1.0, tokens=10, tool_calls=1, files=1)
    b = CostVector(latency=0.5, tokens=5, tool_calls=2, files=0)
    c = a + b
    assert (c.latency, c.tokens, c.tool_calls, c.files) == (1.5, 15, 3, 1)


def test_benchmark_is_deterministic():
    ids1 = [t.task_id for t in build_benchmark(n_per_level=10, seed=7)]
    ids2 = [t.task_id for t in build_benchmark(n_per_level=10, seed=7)]
    assert ids1 == ids2


def test_oracle_solves_everything():
    assert _success_rate(OracleAgent(MODEL)) == 1.0


def test_e3_solves_everything():
    assert _success_rate(E3Agent(MODEL)) == 1.0


def test_max_context_first_solves_everything():
    assert _success_rate(MaxContextFirstAgent(MODEL)) == 1.0


def test_fixed_react_fails_some_level3():
    fr = FixedReActAgent(MODEL)
    l3 = [t for t in TASKS if t.level == 3]
    rate = sum(fr.run(t).success for t in l3) / len(l3)
    assert rate < 0.5   # cannot reach indirect sites without dependency tracing


def test_e3_cheaper_than_max_context_first():
    e3_cost = sum(E3Agent(MODEL).run(t).scalar_cost for t in TASKS)
    mcf_cost = sum(MaxContextFirstAgent(MODEL).run(t).scalar_cost for t in TASKS)
    assert e3_cost < 0.5 * mcf_cost


def test_e3_inspects_far_fewer_files():
    e3_files = sum(E3Agent(MODEL).run(t).files for t in TASKS)
    mcf_files = sum(MaxContextFirstAgent(MODEL).run(t).files for t in TASKS)
    assert e3_files < 0.25 * mcf_files


def test_gmail_case_e3_beats_mcf():
    task = gmail_icon_task()
    e3 = E3Agent(MODEL).run(task)
    mcf = MaxContextFirstAgent(MODEL).run(task)
    assert e3.success and mcf.success
    assert e3.scalar_cost < mcf.scalar_cost
    assert e3.files == 0            # E3 never fully loads an irrelevant file here


def test_estimator_fast_path_on_gmail():
    task = gmail_icon_task()
    env = Environment(task.make_repo(), MODEL)
    st = TaskStateEstimator().estimate(task, env)
    assert st.difficulty == 1 and st.probed is False


def test_estimator_flags_broad_scope():
    obvious = [t for t in TASKS if "obvious" in t.tags][0]
    env = Environment(obvious.make_repo(), MODEL)
    st = TaskStateEstimator().estimate(obvious, env)
    assert st.difficulty == 3


def test_e3_expands_only_on_deceptive_level3():
    e3 = E3Agent(MODEL)
    deceptive = [t for t in TASKS if "deceptive" in t.tags]
    l1 = [t for t in TASKS if t.level == 1]
    assert all(e3.run(t).expanded for t in deceptive)
    assert not any(e3.run(t).expanded for t in l1)


def test_adaptive_retrieval_solves_everything():
    # The strong adaptive baseline reaches indirect sites via its dependency
    # trace, so unlike Fixed ReAct it solves every task.
    assert _success_rate(AdaptiveRetrievalAgent(MODEL)) == 1.0


def test_adaptive_retrieval_cost_between_e3_and_mcf():
    # AR is a genuine, non-straw-man baseline: much cheaper than the exhaustive
    # MCF, yet still costlier than E3 because it lacks an up-front estimate.
    e3 = sum(E3Agent(MODEL).run(t).scalar_cost for t in TASKS)
    ar = sum(AdaptiveRetrievalAgent(MODEL).run(t).scalar_cost for t in TASKS)
    mcf = sum(MaxContextFirstAgent(MODEL).run(t).scalar_cost for t in TASKS)
    assert e3 < ar < mcf


def test_paraphrase_preserves_e3_success_but_degrades_estimator():
    # Held-out wording breaks the estimator's lexical cues (accuracy drops), but
    # E3's success is unchanged because Expand recovers under-scoped tasks.
    std = build_benchmark(n_per_level=20, seed=1)
    par = build_benchmark(n_per_level=20, seed=1, paraphrase=True)
    acc_std = estimator_accuracy(std, MODEL)["accuracy"]
    acc_par = estimator_accuracy(par, MODEL)["accuracy"]
    assert acc_par < acc_std                       # cues genuinely broken
    e3 = E3Agent(MODEL)
    assert sum(e3.run(t).success for t in par) == len(par)   # still 100%


def test_acrr_aggregate_is_success_only():
    # A failed tier must not report a (spurious, possibly negative) ACRR.
    df = run_policies([FixedReActAgent(MODEL)], TASKS, MODEL)
    by_level = summarize_by_level(df)
    l3 = by_level.loc[("FixedReAct", 3)]
    assert l3["success"] == 0.0
    assert l3["acrr"] != l3["acrr"]                # NaN (blank), not a number


def test_weight_sensitivity_favours_e3():
    df = run_policies(
        [MaxContextFirstAgent(MODEL), AdaptiveRetrievalAgent(MODEL),
         FixedReActAgent(MODEL), E3Agent(MODEL)], TASKS, MODEL)
    ws = weight_sensitivity(df, n_samples=500, target="E3")
    assert ws["E3_cheapest_frac"] > 0.9            # robust to the cost weighting


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
