"""Aggregation utilities: Agent Cognitive Redundancy Ratio and summaries."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .policies import RunResult


def acrr(scalar_cost: float, c_min: float) -> float:
    """Agent Cognitive Redundancy Ratio: (C_actual - C_min) / C_min."""
    if c_min <= 0:
        return float("nan")
    return (scalar_cost - c_min) / c_min


def results_to_frame(results: List[RunResult], c_min: Dict[str, float]) -> pd.DataFrame:
    rows = []
    for r in results:
        cmin = c_min[r.task_id]
        rows.append({
            "policy": r.policy,
            "task_id": r.task_id,
            "level": r.level,
            "success": int(r.success),
            "latency": r.latency,
            "tokens": r.tokens,
            "tool_calls": r.tool_calls,
            "files": r.files,
            "scalar_cost": r.scalar_cost,
            "n_actions": r.n_actions,
            "c_min": cmin,
            "acrr": acrr(r.scalar_cost, cmin),
            "est_difficulty": r.est_difficulty,
            "expanded": int(r.expanded),
        })
    return pd.DataFrame(rows)


_AGG = {
    "success": "mean",
    "latency": "mean",
    "tokens": "mean",
    "tool_calls": "mean",
    "files": "mean",
    "scalar_cost": "mean",
    "n_actions": "mean",
    "expanded": "mean",
}


def _acrr_success_only(df: pd.DataFrame, keys) -> pd.Series:
    """Mean ACRR aggregated over *successful* runs only.

    ACRR is defined only for trajectories that pass the acceptance check (a
    cheap failure is not an efficiency).  Averaging it over failed runs is not
    only meaningless, it can yield a spurious *negative* group mean when a
    policy fails more cheaply than the oracle succeeds -- e.g. Fixed ReAct on
    Level 3, whose runs all fail yet cost slightly less than ``C_min``.  We
    therefore mask to successful runs; a group with no successful run yields
    ``NaN`` (rendered as a blank cell rather than a misleading number).
    """
    ok = df[df.success == 1]
    if ok.empty:
        return pd.Series(dtype=float)
    return ok.groupby(keys)["acrr"].mean()


def summarize_overall(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby("policy").agg(_AGG)
    out["acrr"] = _acrr_success_only(df, "policy")
    out["success"] *= 100.0  # percent
    return out.round(3)


def summarize_by_level(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby(["policy", "level"]).agg(_AGG)
    out["acrr"] = _acrr_success_only(df, ["policy", "level"])
    out["success"] *= 100.0
    return out.round(3)


def reduction_vs(df: pd.DataFrame, baseline: str, target: str) -> Dict[str, float]:
    """Percent reduction of ``target`` relative to ``baseline`` on shared metrics."""
    b = df[df.policy == baseline].mean(numeric_only=True)
    t = df[df.policy == target].mean(numeric_only=True)
    out = {}
    for col in ("latency", "tokens", "tool_calls", "files", "scalar_cost", "n_actions"):
        if b[col] > 0:
            out[col] = round(100.0 * (b[col] - t[col]) / b[col], 1)
    return out


_AXES = ("latency", "tokens", "tool_calls", "files")


def weight_sensitivity(df: pd.DataFrame, n_samples: int = 4000,
                       seed: int = 20260712,
                       target: str = "E3") -> Dict[str, object]:
    """Monte-Carlo robustness of the cost ordering to the weights.

    The scalar cost is linear in the four axes, so for *any* weight vector
    ``(alpha, beta, gamma, delta)`` a policy's mean cost is that vector dotted
    with its mean axis usage -- no re-simulation needed.  We draw many weight
    vectors from broad, deliberately unfavourable ranges (each axis independent,
    ``beta`` and ``delta`` allowed to reach 0 so that a weighting can switch off
    exactly the token/file axes on which ``target`` wins most) and ask how often
    ``target`` remains the cheapest policy that still solves every task.

    Returns a summary dict; also usable to drive a distribution figure via the
    per-sample reductions in ``raw``.
    """
    axes = list(_AXES)
    means = df.groupby("policy")[axes].mean()
    succ = df.groupby("policy")["success"].mean()
    full = sorted(succ[succ >= 0.999].index)          # 100%-success policies only
    rng = np.random.default_rng(seed)
    W = np.stack([
        rng.uniform(0.5, 2.0, n_samples),   # alpha (latency)
        rng.uniform(0.0, 0.1, n_samples),   # beta  (tokens)
        rng.uniform(0.0, 2.0, n_samples),   # gamma (tool calls)
        rng.uniform(0.0, 3.0, n_samples),   # delta (files)
    ], axis=1)                                          # (n, 4)
    vecs = {p: means.loc[p, axes].to_numpy(dtype=float) for p in means.index}
    cost = {p: W @ vecs[p] for p in means.index}        # each (n,)

    out: Dict[str, object] = {
        "n_samples": n_samples,
        "full_success_policies": full,
        "raw": {},
    }
    tcost = cost[target]
    for p in full:
        if p == target:
            continue
        red = 100.0 * (cost[p] - tcost) / cost[p]
        out["raw"][p] = red
        out[f"{target}_cheaper_than_{p}_frac"] = float(np.mean(tcost < cost[p]))
        out[f"reduction_vs_{p}_median"] = float(np.median(red))
        out[f"reduction_vs_{p}_p05"] = float(np.percentile(red, 5))
        out[f"reduction_vs_{p}_p95"] = float(np.percentile(red, 95))

    others = [cost[p] for p in full if p != target]
    if others:
        cheapest = np.all(np.stack([tcost < o for o in others]), axis=0)
        out[f"{target}_cheapest_frac"] = float(np.mean(cheapest))

    # Corner case: delta = 0 (no penalty at all for pulling files into context),
    # the single weighting most hostile to target's file-axis advantage.
    W0 = W.copy(); W0[:, 3] = 0.0
    cost0 = {p: W0 @ vecs[p] for p in means.index}
    for p in full:
        if p == target:
            continue
        out[f"{target}_cheaper_than_{p}_frac_delta0"] = float(
            np.mean(cost0[target] < cost0[p]))
    return out
