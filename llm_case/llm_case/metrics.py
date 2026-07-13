"""Aggregation: per-policy summaries, ACRR vs the measured oracle, and the
head-line E3-vs-baseline reductions.

The critique this whole case study answers is that the simulated head-line
leans on a mechanical worst-case baseline. Here the head-line is the reduction
of a real E3-prompted agent against *other real agents* (a plain ReAct agent and
a "be thorough" agent), plus ACRR against a **measured** minimum-sufficient
oracle. ACRR is averaged over successful runs only, exactly as in the paper.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .agent import RunResult
from .tasks import OracleResult


def acrr(scalar_cost: float, c_min: float) -> float:
    if c_min is None or c_min <= 0:
        return float("nan")
    return (scalar_cost - c_min) / c_min


def results_to_frame(results: List[RunResult],
                     oracles: Dict[str, OracleResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        o = oracles.get(r.task_id)
        cmin = o.scalar_cost if o is not None else float("nan")
        rows.append({
            "policy": r.policy,
            "task_id": r.task_id,
            "level": r.level,
            "backend": r.backend,
            "model": r.model,
            "success": int(r.success),
            "latency": r.latency,
            "tokens": r.tokens,
            "in_tokens": r.in_tokens,
            "out_tokens": r.out_tokens,
            "tool_calls": r.tool_calls,
            "files": r.files,
            "scalar_cost": r.scalar_cost,
            "n_llm_turns": r.n_llm_turns,
            "steps": r.steps,
            "stop_reason": r.stop_reason,
            "c_min": cmin,
            "acrr": acrr(r.scalar_cost, cmin) if r.success else float("nan"),
            "error": r.error or "",
        })
    return pd.DataFrame(rows)


_AGG = {
    "success": "mean",
    "latency": "mean",
    "tokens": "mean",
    "in_tokens": "mean",
    "out_tokens": "mean",
    "tool_calls": "mean",
    "files": "mean",
    "scalar_cost": "mean",
    "n_llm_turns": "mean",
    "steps": "mean",
}


def _acrr_success_only(df: pd.DataFrame, keys) -> pd.Series:
    ok = df[df.success == 1]
    if ok.empty:
        return pd.Series(dtype=float)
    return ok.groupby(keys)["acrr"].mean()


def summarize_overall(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby("policy").agg(_AGG)
    out["acrr"] = _acrr_success_only(df, "policy")
    out["success"] *= 100.0
    return out.round(3)


def summarize_by_level(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby(["policy", "level"]).agg(_AGG)
    out["acrr"] = _acrr_success_only(df, ["policy", "level"])
    out["success"] *= 100.0
    return out.round(3)


def reduction_vs(df: pd.DataFrame, baseline: str, target: str) -> Dict[str, float]:
    """Percent reduction of ``target`` relative to ``baseline`` on shared axes."""
    b = df[df.policy == baseline].mean(numeric_only=True)
    t = df[df.policy == target].mean(numeric_only=True)
    out: Dict[str, float] = {}
    for col in ("latency", "tokens", "tool_calls", "files", "scalar_cost"):
        if col in b and b[col] > 0:
            out[col] = round(100.0 * (b[col] - t[col]) / b[col], 1)
    return out


def headline(df: pd.DataFrame, target: str = "E3",
             baselines=("MCF_Thorough", "ReAct")) -> Dict[str, Dict[str, float]]:
    present = set(df.policy.unique())
    return {b: reduction_vs(df, b, target) for b in baselines
            if b in present and target in present}
