"""E3: Estimate, Execute, Expand -- a task-aware execution framework and the
Minimum-Sufficient-Execution benchmark (MSE-Bench).

Reference implementation accompanying the paper
"Do AI Agents Know When a Task Is Simple? Toward Complexity-Aware Reasoning and
Execution."
"""

from .costs import CostModel, CostVector, Ledger
from .environment import Environment, Repository
from .tasks import Site, Task
from .estimator import TaskState, TaskStateEstimator
from .benchmark import build_benchmark, benchmark_stats, gmail_icon_task
from .policies import (
    E3Agent,
    FixedReActAgent,
    MaxContextFirstAgent,
    AdaptiveRetrievalAgent,
    OracleAgent,
    RunResult,
    ablation_policies,
    default_policies,
)
from .metrics import (
    acrr,
    results_to_frame,
    summarize_overall,
    summarize_by_level,
    reduction_vs,
    weight_sensitivity,
)
from .runner import compute_c_min, run_policies, run_default
from .analysis import (
    Trajectory,
    traced_run,
    phase_summary,
    estimator_confusion,
    estimator_accuracy,
    estimator_report,
    PHASES,
)

__all__ = [
    "CostModel", "CostVector", "Ledger",
    "Environment", "Repository",
    "Site", "Task",
    "TaskState", "TaskStateEstimator",
    "build_benchmark", "benchmark_stats", "gmail_icon_task",
    "E3Agent", "FixedReActAgent", "MaxContextFirstAgent", "OracleAgent",
    "AdaptiveRetrievalAgent",
    "RunResult", "ablation_policies", "default_policies",
    "acrr", "results_to_frame", "summarize_overall", "summarize_by_level",
    "reduction_vs", "weight_sensitivity",
    "compute_c_min", "run_policies", "run_default",
    "Trajectory", "traced_run", "phase_summary", "estimator_confusion",
    "estimator_accuracy", "estimator_report", "PHASES",
]

__version__ = "1.2.0"
