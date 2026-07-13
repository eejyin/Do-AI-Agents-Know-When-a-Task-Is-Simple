"""Experiment driver for the real-LLM case study.

Runs every (policy x task x repeat) through the real agent loop against a real
provider, measures the oracle ``C_min`` for each task, and writes ``results/``
CSVs plus per-run transcripts. Import :func:`run_suite` or use
``scripts/run_llm_case.py``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .accounting import CostModel
from .agent import RunResult, run_agent
from .llm_client import make_backend
from .metrics import (headline, results_to_frame, summarize_by_level,
                      summarize_overall)
from .prompts import POLICIES
from .tasks import OracleResult, get_tasks

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "results"


@dataclass
class SuiteConfig:
    backend: str = "anthropic"
    model: str = "claude-3-5-sonnet-latest"
    policies: List[str] = field(default_factory=lambda: ["MCF_Thorough", "ReAct", "E3"])
    task_ids: Optional[List[str]] = None
    repeats: int = 1
    max_steps: int = 16
    max_tokens: int = 4096
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    out_dir: Path = DEFAULT_OUT
    keep_transcripts: bool = True


def compute_oracles(tasks, model: CostModel) -> Dict[str, OracleResult]:
    return {t.task_id: t.oracle(model) for t in tasks}


def _backend_kwargs(cfg: SuiteConfig) -> dict:
    kw: dict = {"max_tokens": cfg.max_tokens}
    if cfg.api_key:
        kw["api_key"] = cfg.api_key
    if cfg.base_url:
        kw["base_url"] = cfg.base_url
    return kw


def run_suite(cfg: SuiteConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    cost_model = CostModel()
    tasks = get_tasks(cfg.task_ids)
    if not tasks:
        raise ValueError("no tasks selected")
    oracles = compute_oracles(tasks, cost_model)

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcripts").mkdir(exist_ok=True)

    results: List[RunResult] = []
    for task in tasks:
        for policy in cfg.policies:
            if policy not in POLICIES:
                raise ValueError(f"unknown policy '{policy}'; choose from {list(POLICIES)}")
            system = POLICIES[policy]
            for rep in range(cfg.repeats):
                backend = make_backend(cfg.backend, cfg.model, system, **_backend_kwargs(cfg))
                res = run_agent(task, policy, system, backend, cfg.model,
                                max_steps=cfg.max_steps, cost_model=cost_model)
                results.append(res)
                if cfg.keep_transcripts:
                    tp = out / "transcripts" / f"{task.task_id}__{policy}__r{rep}.json"
                    payload = {k: v for k, v in asdict(res).items() if k != "transcript"}
                    tp.write_text(json.dumps(
                        {"result": payload, "transcript": res.transcript},
                        indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"[{task.task_id} | {policy} | r{rep}] "
                      f"success={res.success} tokens={res.tokens} files={res.files} "
                      f"tool_calls={res.tool_calls} cost={res.scalar_cost} "
                      f"stop={res.stop_reason}"
                      + (f" ERR={res.error}" if res.error else ""))

    df = results_to_frame(results, oracles)
    df.to_csv(out / "llm_runs.csv", index=False)
    pd.DataFrame([asdict(o) for o in oracles.values()]).to_csv(out / "oracle.csv", index=False)

    overall = summarize_overall(df)
    by_level = summarize_by_level(df)
    hl = headline(df)
    overall.to_csv(out / "summary_overall.csv")
    by_level.to_csv(out / "summary_by_level.csv")
    (out / "headline.json").write_text(json.dumps(hl, indent=2), encoding="utf-8")

    print("\n== Oracle C_min (measured) ==")
    print(pd.DataFrame([asdict(o) for o in oracles.values()])
          [["task_id", "level", "success", "tokens", "tool_calls", "files", "scalar_cost"]]
          .to_string(index=False))
    print("\n== Overall (per policy) ==")
    print(overall.to_string())
    print("\n== By level ==")
    print(by_level.to_string())
    print("\n== Head-line reductions: E3 vs baselines (percent fewer) ==")
    print(json.dumps(hl, indent=2))
    return df, overall, by_level, hl
