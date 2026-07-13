"""Trajectory- and estimator-level analyses that expose *how* E3 saves effort.

The aggregate tables (``runs_default.csv`` etc.) answer *how much* each policy
spends.  This module answers the more revealing question -- *where* and *when*
that spend happens, and *why* the estimator is safe to keep cheap:

* :func:`traced_run` replays a policy and returns its trajectory as a running
  cost curve (the resource spent after every single action), so redundancy is
  visible as it accumulates rather than only as a final total;
* :func:`estimator_confusion` scores the transparent task-state estimator
  against ground-truth complexity, making the *deliberate* under-estimation of
  deceptive tasks -- the thing the Expand stage exists to catch -- measurable;
* :func:`phase_summary` attributes each policy's cost to the coarse phases
  (orient / gather / reason / act / verify) an engineer would recognise.

Everything here is additive and read-only with respect to the benchmark: it
re-reads ledgers and re-runs the (side-effect-free) estimator, and therefore
never perturbs any number the paper reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .costs import CostModel, Ledger
from .environment import Environment
from .estimator import TaskStateEstimator
from .policies import Policy, RunResult
from .tasks import Task

# Map every low-level tool call to the phase of work it belongs to.  This is the
# vocabulary a human reviewer uses when they say an agent "spent all its time
# reading files instead of editing".
PHASE_OF: Dict[str, str] = {
    "list_dir": "orient",
    "search": "gather",
    "read_range": "gather",
    "inspect_file": "gather",
    "dependency_trace": "gather",
    "reason": "reason",
    "edit": "act",
    "verify": "verify",
    "verify_heavy": "verify",
}
PHASES: List[str] = ["orient", "gather", "reason", "act", "verify"]


@dataclass
class Trajectory:
    """A single policy run unrolled into per-action cumulative curves."""

    policy: str
    task_id: str
    actions: List[str]
    cum_cost: List[float]   # length len(actions)+1, starts at 0.0
    cum_files: List[int]    # length len(actions)+1, starts at 0
    success: bool
    total_cost: float

    def phase_costs(self, model: CostModel) -> Dict[str, float]:
        """Weighted scalar cost attributed to each coarse phase."""
        out = {p: 0.0 for p in PHASES}
        ledger = Ledger([(a, cv) for a, cv in self._entries])  # type: ignore[attr-defined]
        for action, cv in ledger.entries:
            out[PHASE_OF.get(action, "reason")] += model.scalar(cv)
        return out


def _ledger_of(result: RunResult) -> Ledger:
    return Ledger(list(result.ledger or []))


def traced_run(policy: Policy, task: Task) -> Trajectory:
    """Run ``policy`` on ``task`` and unroll the trajectory into cost curves."""
    res = policy.run(task)
    ledger = _ledger_of(res)
    traj = Trajectory(
        policy=res.policy,
        task_id=res.task_id,
        actions=[a for a, _ in ledger.entries],
        cum_cost=ledger.cost_trace(policy.model),
        cum_files=ledger.files_trace(),
        success=res.success,
        total_cost=res.scalar_cost,
    )
    # Stash raw entries for phase attribution without widening the public shape.
    traj._entries = ledger.entries  # type: ignore[attr-defined]
    return traj


def phase_summary(policies: List[Policy], task: Task,
                  model: Optional[CostModel] = None) -> pd.DataFrame:
    """Per-policy weighted cost broken down by coarse phase, for one task."""
    model = model or CostModel()
    rows = []
    for pol in policies:
        traj = traced_run(pol, task)
        pc = traj.phase_costs(model)
        pc.update({"policy": traj.policy, "total": traj.total_cost})
        rows.append(pc)
    return pd.DataFrame(rows).set_index("policy")[PHASES + ["total"]]


def estimator_confusion(tasks: List[Task],
                        model: Optional[CostModel] = None) -> pd.DataFrame:
    """3x3 count matrix: rows = true level, cols = estimated difficulty.

    The off-diagonal *below* the diagonal (true level > estimate) is the set of
    tasks the estimator under-scopes -- overwhelmingly the deceptive Level-3
    tasks whose localized wording hides an indirect dependency.  Those are
    exactly the runs the Expand stage must rescue, so this matrix is the
    quantitative statement of why optimistic estimation is safe.
    """
    model = model or CostModel()
    est = TaskStateEstimator()
    m = np.zeros((3, 3), dtype=int)
    for t in tasks:
        env = Environment(t.make_repo(), model)
        st = est.estimate(t, env)
        m[t.level - 1, st.difficulty - 1] += 1
    return pd.DataFrame(m, index=[1, 2, 3], columns=[1, 2, 3])


def estimator_accuracy(tasks: List[Task],
                       model: Optional[CostModel] = None) -> Dict[str, float]:
    """Scalar summary of the confusion matrix: exact-level accuracy + scoping.

    ``accuracy``      -- fraction of tasks whose estimated difficulty equals the
                         ground-truth level (the diagonal of the matrix);
    ``under_scoped``  -- fraction predicted *below* their true level (the cases
                         the Expand stage must rescue);
    ``over_scoped``   -- fraction predicted *above* their true level (wasted
                         up-front scope).
    """
    m = estimator_confusion(tasks, model).to_numpy()
    total = int(m.sum())
    diag = int(np.trace(m))
    under = int(np.tril(m, k=-1).sum())   # true level (row) > estimate (col)
    over = int(np.triu(m, k=1).sum())     # estimate (col) > true level (row)
    return {
        "accuracy": diag / total,
        "under_scoped": under / total,
        "over_scoped": over / total,
        "n": total,
    }


def estimator_report(tasks: List[Task],
                     model: Optional[CostModel] = None) -> pd.DataFrame:
    """Per-task estimator record: true level, estimate, confidence, probe use."""
    model = model or CostModel()
    est = TaskStateEstimator()
    rows = []
    for t in tasks:
        env = Environment(t.make_repo(), model)
        st = est.estimate(t, env)
        rows.append({
            "task_id": t.task_id,
            "true_level": t.level,
            "est_difficulty": st.difficulty,
            "confidence": st.confidence,
            "probed": st.probed,
            "under_scoped": st.difficulty < t.level,
            "deceptive": "deceptive" in t.tags,
        })
    return pd.DataFrame(rows)
