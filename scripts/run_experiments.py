"""Run all MSE-Bench experiments and write result tables to ``code/results/``.

Usage (from the ``code`` directory or anywhere)::

    python scripts/run_experiments.py [--n-per-level 40] [--seed 20260712]

Outputs (CSV/JSON) are deterministic given the seed and cost model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from e3 import (  # noqa: E402
    CostModel,
    OracleAgent,
    ablation_policies,
    benchmark_stats,
    build_benchmark,
    default_policies,
    estimator_accuracy,
    reduction_vs,
    results_to_frame,
    run_policies,
    summarize_by_level,
    summarize_overall,
    weight_sensitivity,
)
from e3.runner import compute_c_min  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-level", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20260712)
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = CostModel()

    tasks = build_benchmark(n_per_level=args.n_per_level, seed=args.seed)
    stats = benchmark_stats(tasks)
    print("MSE-Bench composition:", stats)

    # -- Main comparison ---------------------------------------------------
    df = run_policies(default_policies(model), tasks, model)
    df.to_csv(RESULTS_DIR / "runs_default.csv", index=False)

    overall = summarize_overall(df)
    by_level = summarize_by_level(df)
    overall.to_csv(RESULTS_DIR / "summary_overall.csv")
    by_level.to_csv(RESULTS_DIR / "summary_by_level.csv")

    print("\n=== Overall (mean over all tasks) ===")
    print(overall.to_string())
    print("\n=== By level ===")
    print(by_level.to_string())

    # -- Reductions of E3 relative to the baselines ------------------------
    reductions = reduction_vs(df, baseline="MaxContextFirst", target="E3")
    with open(RESULTS_DIR / "reductions_e3_vs_mcf.json", "w") as fh:
        json.dump(reductions, fh, indent=2)
    print("\n=== E3 reduction vs MaxContextFirst (%) ===")
    print(json.dumps(reductions, indent=2))

    red_rar = reduction_vs(df, baseline="AdaptiveRetrieval", target="E3")
    with open(RESULTS_DIR / "reductions_e3_vs_rar.json", "w") as fh:
        json.dump(red_rar, fh, indent=2)
    print("\n=== E3 reduction vs AdaptiveRetrieval (strong adaptive baseline, %) ===")
    print(json.dumps(red_rar, indent=2))

    # -- Motivating Gmail-icon case (per-policy ACRR) ----------------------
    gmail = df[df.task_id == "gmail_icon"][
        ["policy", "success", "latency", "tokens", "tool_calls",
         "files", "scalar_cost", "n_actions", "c_min", "acrr"]
    ].copy()
    gmail.to_csv(RESULTS_DIR / "gmail_case.csv", index=False)
    print("\n=== Motivating case: gmail_icon ===")
    print(gmail.to_string(index=False))

    # -- Oracle reference (C_min sanity) -----------------------------------
    c_min = compute_c_min(tasks, model)
    oracle_df = results_to_frame([OracleAgent(model).run(t) for t in tasks], c_min)
    oracle_df.to_csv(RESULTS_DIR / "oracle.csv", index=False)
    print(f"\nOracle success rate: {100 * oracle_df.success.mean():.1f}%  "
          f"(mean C_min = {oracle_df.scalar_cost.mean():.2f})")

    # -- Ablation ----------------------------------------------------------
    abl = run_policies(ablation_policies(model), tasks, model)
    abl.to_csv(RESULTS_DIR / "runs_ablation.csv", index=False)
    abl_overall = summarize_overall(abl)
    abl_by_level = summarize_by_level(abl)
    abl_overall.to_csv(RESULTS_DIR / "ablation_overall.csv")
    abl_by_level.to_csv(RESULTS_DIR / "ablation_by_level.csv")
    print("\n=== Ablation (overall) ===")
    print(abl_overall.to_string())
    print("\n=== Ablation (by level) ===")
    print(abl_by_level.to_string())

    # -- Robustness 1: held-out (paraphrased) instruction wording ----------
    # Rewrite every instruction with vocabulary disjoint from the estimator's
    # keyword lists.  This deliberately breaks the estimator's lexical cues to
    # test whether E3's success is a property of the Estimate+Expand architecture
    # or merely of keywords matching the benchmark's own templates.
    para_tasks = build_benchmark(n_per_level=args.n_per_level, seed=args.seed,
                                 paraphrase=True)
    para_df = run_policies(default_policies(model), para_tasks, model)
    para_df.to_csv(RESULTS_DIR / "runs_paraphrase.csv", index=False)
    para_overall = summarize_overall(para_df)
    para_overall.to_csv(RESULTS_DIR / "paraphrase_overall.csv")

    acc_std = estimator_accuracy(tasks, model)
    acc_par = estimator_accuracy(para_tasks, model)
    rob_rows = []
    for label, sub, acc in [("original", df, acc_std),
                            ("paraphrased", para_df, acc_par)]:
        e3 = sub[sub.policy == "E3"]
        rob_rows.append({
            "wording": label,
            "estimator_accuracy": round(acc["accuracy"], 3),
            "estimator_under_scoped": round(acc["under_scoped"], 3),
            "E3_success": round(100.0 * e3.success.mean(), 1),
            "E3_cost": round(e3.scalar_cost.mean(), 3),
            "E3_expanded_frac": round(e3.expanded.mean(), 3),
            "E3_acrr": round(e3[e3.success == 1].acrr.mean(), 3),
        })
    robustness = pd.DataFrame(rob_rows)
    robustness.to_csv(RESULTS_DIR / "paraphrase_robustness.csv", index=False)
    print("\n=== Robustness to held-out (paraphrased) wording ===")
    print(robustness.to_string(index=False))

    # -- Robustness 2: sensitivity of the cost ordering to the weights -----
    ws = weight_sensitivity(df, n_samples=4000, seed=args.seed, target="E3")
    ws_rows = []
    for p in ws["full_success_policies"]:
        if p == "E3":
            continue
        ws_rows.append({
            "vs_policy": p,
            "E3_cheaper_frac": round(ws[f"E3_cheaper_than_{p}_frac"], 4),
            "reduction_median_%": round(ws[f"reduction_vs_{p}_median"], 1),
            "reduction_p05_%": round(ws[f"reduction_vs_{p}_p05"], 1),
            "reduction_p95_%": round(ws[f"reduction_vs_{p}_p95"], 1),
            "E3_cheaper_frac_delta0": round(ws[f"E3_cheaper_than_{p}_frac_delta0"], 4),
        })
    ws_df = pd.DataFrame(ws_rows)
    ws_df.to_csv(RESULTS_DIR / "weight_sensitivity.csv", index=False)
    print(f"\n=== Cost-weight sensitivity ({ws['n_samples']} random weightings; "
          f"E3 cheapest of all 100%-success policies in "
          f"{100 * ws['E3_cheapest_frac']:.1f}% of draws) ===")
    print(ws_df.to_string(index=False))

    print(f"\nAll result tables written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
