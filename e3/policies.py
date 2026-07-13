"""Agent policies evaluated on MSE-Bench.

All policies share the same underlying capability -- given access to a file's
content they can perform the correct edit -- so the *only* thing that differs is
how much context they gather and how they allocate effort.  Editability is
derived purely from what a policy has observed in the environment:

* a **direct** site is editable once its file has been *observed* (a search hit
  or any read is enough -- the agent saw the exact token);
* an **indirect** site is editable only once its file has been *fully inspected*
  (the token is not in the grep output; you must read the file to find it).

Policies:

* :class:`MaxContextFirstAgent` -- the "thorough" default: walk the whole tree,
  read every file, reason about the architecture, then edit and run the suite.
* :class:`FixedReActAgent` -- a fixed search+read+edit+test loop with no
  adaptation to task complexity.
* :class:`E3Agent` -- Estimate an initial operating point, Execute the minimum
  viable path, and Expand scope only if verification fails.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .costs import CostModel
from .environment import Environment
from .estimator import TaskState, TaskStateEstimator
from .tasks import Task


@dataclass
class RunResult:
    policy: str
    task_id: str
    level: int
    success: bool
    latency: float
    tokens: int
    tool_calls: int
    files: int
    scalar_cost: float
    n_actions: int
    est_difficulty: Optional[int] = None
    expanded: bool = False
    # Ordered (action_name, CostVector) log of the whole trajectory.  Kept in
    # memory only (never serialised to the result CSVs) so that analyses can
    # reconstruct *how* the cost accumulated step by step without changing any
    # of the aggregate numbers the paper reports.
    ledger: Optional[list] = field(default=None, repr=False, compare=False)


def _apply_reachable_sites(env: Environment, task: Task) -> None:
    """Edit every required site the policy can currently reach (idempotent)."""
    for s in task.sites:
        reachable = (
            s.file in env.observed_files if s.kind == "direct"
            else s.file in env.inspected_files
        )
        if reachable and s.old in env.repo.files.get(s.file, ""):
            env.edit(s.file, s.old, s.new)


def _result(policy: str, task: Task, env: Environment, **kw) -> RunResult:
    cv = env.total_cost_vector()
    return RunResult(
        policy=policy,
        task_id=task.task_id,
        level=task.level,
        success=task.checker(env.repo.files),
        latency=cv.latency,
        tokens=cv.tokens,
        tool_calls=cv.tool_calls,
        files=cv.files,
        scalar_cost=env.scalar_cost(),
        n_actions=env.ledger.action_count(),
        ledger=list(env.ledger.entries),
        **kw,
    )


class Policy:
    name = "policy"

    def __init__(self, model: Optional[CostModel] = None):
        self.model = model or CostModel()

    def run(self, task: Task) -> RunResult:  # pragma: no cover - interface
        raise NotImplementedError


class OracleAgent(Policy):
    """Runs the minimum-sufficient trajectory; defines the C_min reference."""

    name = "Oracle"

    def run(self, task: Task) -> RunResult:
        env = Environment(task.make_repo(), self.model)
        task.oracle(env)
        return _result(self.name, task, env)


class MaxContextFirstAgent(Policy):
    """Read everything first, then act -- the over-thinking default."""

    name = "MaxContextFirst"

    def run(self, task: Task) -> RunResult:
        env = Environment(task.make_repo(), self.model)
        # Full directory walk.
        for d in sorted(env.repo.dirs()):
            env.list_dir(d)
        # Read every file in the repository.
        for f in sorted(env.repo.files):
            env.inspect_file(f)
        # "Understand the architecture and dependencies."
        env.reason(1200)
        _apply_reachable_sites(env, task)
        ok = env.verify(task.checker, heavy=True)
        if not ok:  # one defensive retry
            env.reason(400)
            _apply_reachable_sites(env, task)
            env.verify(task.checker, heavy=True)
        return _result(self.name, task, env)


class FixedReActAgent(Policy):
    """A fixed search -> read hits -> edit -> test loop; no scope adaptation."""

    name = "FixedReAct"

    def run(self, task: Task) -> RunResult:
        env = Environment(task.make_repo(), self.model)
        hits = env.search(task.symbol)
        env.reason(200)
        for f in sorted(hits):
            env.read_range(f, approx_chars=300)
        _apply_reachable_sites(env, task)
        env.verify(task.checker, heavy=True)
        return _result(self.name, task, env)


class AdaptiveRetrievalAgent(Policy):
    """A strong *adaptive* baseline: retrieve relevant context, then act.

    This is the comparison that the deliberately over-cautious
    :class:`MaxContextFirstAgent` cannot provide, and the one a reviewer will
    ask for.  It never reads the whole repository.  Instead it emulates the
    common retrieval-augmented / routing agent pattern -- in the spirit of
    cost-aware routers such as RouteLLM, per-step effort selectors such as Ares,
    and LLM-vs-agent routers such as BoundaryRouter: search for the salient
    token, fully read the *retrieved* files, and -- whenever the retrieval shows
    a cross-file footprint -- follow their imports so that indirect
    (alias/re-export) sites are always reached before editing and running the
    acceptance test.

    Effort therefore scales with the task's retrieved footprint, so the policy
    is genuinely adaptive and reaches full success on every tier.  What it lacks
    is an *up-front task-difficulty estimate*: with no cheap prediction of
    scope, it conservatively reads every retrieved file in full and runs the
    heavy acceptance check even on a trivially local edit.  E3's Estimate stage
    is exactly what removes that residual over-provisioning, so the gap between
    this baseline and E3 isolates the value of estimation rather than of
    adaptivity in general.
    """

    name = "AdaptiveRetrieval"

    def run(self, task: Task) -> RunResult:
        env = Environment(task.make_repo(), self.model)
        hits = env.search(task.symbol)
        env.reason(150)
        # Retrieval-augmented context: fully read every retrieved file.
        for f in sorted(hits):
            env.inspect_file(f)
        # A cross-file footprint triggers a dependency trace so that indirect
        # sites behind an import alias are always reached (this is what keeps
        # the baseline at 100% success on repository-level tasks).
        if len(hits) > 1:
            for f in env.dependency_trace(hits):
                if f not in env.inspected_files:   # don't re-read a file already in context
                    env.inspect_file(f)
        _apply_reachable_sites(env, task)
        ok = env.verify(task.checker, heavy=True)
        if not ok:  # one defensive retry, mirroring MaxContextFirst
            env.reason(200)
            _apply_reachable_sites(env, task)
            env.verify(task.checker, heavy=True)
        return _result(self.name, task, env)


class E3Agent(Policy):
    """Estimate an initial operating point, Execute minimally, Expand if needed."""

    def __init__(self, model: Optional[CostModel] = None,
                 use_estimate: bool = True, use_expand: bool = True,
                 max_expansions: int = 2):
        super().__init__(model)
        self.estimator = TaskStateEstimator()
        self.use_estimate = use_estimate
        self.use_expand = use_expand
        self.max_expansions = max_expansions

    @property
    def name(self) -> str:  # type: ignore[override]
        if self.use_estimate and self.use_expand:
            return "E3"
        if not self.use_estimate:
            return "E3-NoEstimate"
        return "E3-NoExpand"

    def _execute(self, env: Environment, task: Task, level: int,
                 state: TaskState, hits) -> bool:
        env.reason(60 * level)
        # Level 3: follow imports and fully inspect importer files (finds
        # indirect sites that grep cannot see). Trace from the remembered hits.
        if level >= 3:
            for f in env.dependency_trace(hits):
                env.inspect_file(f)
        # Read the direct hits (grants edit access to direct sites).
        for f in sorted(hits):
            env.read_range(f, approx_chars=250)
        _apply_reachable_sites(env, task)
        heavy = state.heavy_verify or level >= 3
        return env.verify(task.checker, heavy=heavy)

    def run(self, task: Task) -> RunResult:
        env = Environment(task.make_repo(), self.model)
        if self.use_estimate:
            state = self.estimator.estimate(task, env)
            level = state.difficulty
        else:
            # No estimator: start from the most optimistic minimal scope.
            state = TaskState(difficulty=1, scope_files=1, risk="low",
                              confidence=0.5, probed=False, hits=None,
                              rationale="no estimator; start minimal")
            level = 1

        # Remember the search hits once (reuse the probe if the estimator spent
        # one); the agent does not re-grep a codebase it has already scanned.
        hits = state.hits if state.hits is not None else env.search(task.symbol)

        success = self._execute(env, task, level, state, hits)
        expanded = False
        n = 0
        while (not success) and self.use_expand and level < 3 and n < self.max_expansions:
            level += 1
            expanded = True
            n += 1
            success = self._execute(env, task, level, state, hits)

        return _result(self.name, task, env,
                       est_difficulty=state.difficulty, expanded=expanded)


def default_policies(model: Optional[CostModel] = None):
    return [
        MaxContextFirstAgent(model),
        FixedReActAgent(model),
        AdaptiveRetrievalAgent(model),
        E3Agent(model),
    ]


def ablation_policies(model: Optional[CostModel] = None):
    return [
        E3Agent(model),
        E3Agent(model, use_expand=False),
        E3Agent(model, use_estimate=False),
    ]
