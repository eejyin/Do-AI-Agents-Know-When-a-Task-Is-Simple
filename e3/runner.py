"""Experiment runner: evaluate policies over MSE-Bench and collect metrics."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from .benchmark import build_benchmark
from .costs import CostModel
from .metrics import results_to_frame
from .policies import Policy, RunResult, default_policies
from .tasks import Task


def compute_c_min(tasks: List[Task], model: Optional[CostModel] = None) -> Dict[str, float]:
    return {t.task_id: t.oracle_cost(model) for t in tasks}


def run_policies(policies: List[Policy], tasks: List[Task],
                 model: Optional[CostModel] = None) -> pd.DataFrame:
    c_min = compute_c_min(tasks, model)
    results: List[RunResult] = []
    for policy in policies:
        for task in tasks:
            results.append(policy.run(task))
    return results_to_frame(results, c_min)


def run_default(n_per_level: int = 40, seed: int = 20260712,
                model: Optional[CostModel] = None) -> pd.DataFrame:
    tasks = build_benchmark(n_per_level=n_per_level, seed=seed)
    model = model or CostModel()
    return run_policies(default_policies(model), tasks, model)
