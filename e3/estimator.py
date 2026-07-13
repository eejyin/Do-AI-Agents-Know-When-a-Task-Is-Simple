"""The *Estimate* stage of E3: build an initial operating point for a task.

Before spending any execution budget, the estimator reads the instruction and
(when the wording is ambiguous) performs **at most one** cheap probe -- a single
``search`` for the salient token -- to predict a task state

    x0 = (difficulty, scope, risk, confidence).

This is the agent analogue of the initial point a power-flow solver picks before
Newton-Raphson iterations: it need not be the answer, only a good starting
region that keeps the subsequent search short and stable.

The estimator is intentionally simple and transparent (lexical features + one
probe) so that the benchmark is fully reproducible without any model API.  It is
deliberately *imperfect*: localized-sounding instructions that hide an indirect
dependency (the ``deceptive`` Level-3 tasks) are under-estimated, which is
exactly what the *Expand* stage exists to recover from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional

from .environment import Environment
from .tasks import Task

_BROAD = (
    "refactor", "across", "entire", "whole", "everywhere", "every call",
    "codebase", "all call", "re-export", "re-exported", "migrate", "redesign",
    "integrate", "throughout", "all usages", "all references",
)
_LOCAL = ("replace", "fix", "typo", "update the", "change the", "tweak", "rename the constant")
_FILE_RE = re.compile(r"\b[\w./-]+\.(py|js|ts|css|html|md|txt|json|svg)\b")
_QUOTE_RE = re.compile(r"'[^']+'")


@dataclass
class TaskState:
    difficulty: int          # estimated level 1/2/3
    scope_files: int         # estimated number of files to touch
    risk: str                # "low" | "medium" | "high"
    confidence: float        # 0..1
    probed: bool             # whether a search probe was spent
    hits: Optional[Dict[str, int]]
    rationale: str

    @property
    def heavy_verify(self) -> bool:
        return self.difficulty >= 3 or self.risk == "high"


class TaskStateEstimator:
    """Predicts an initial operating point from the query (+ optional probe)."""

    def estimate(self, task: Task, env: Environment) -> TaskState:
        text = task.instruction.lower()
        has_file = bool(_FILE_RE.search(task.instruction))
        n_quotes = len(_QUOTE_RE.findall(task.instruction))
        broad = any(w in text for w in _BROAD)
        local = any(w in text for w in _LOCAL)

        # -- Fast path: unambiguously localized single-file edit (no probe). --
        if has_file and n_quotes >= 1 and not broad:
            return TaskState(
                difficulty=1, scope_files=1, risk="low", confidence=0.9,
                probed=False, hits=None,
                rationale="explicit file + quoted literal + no broad-scope cues",
            )

        # -- Broad-scope wording: commit to repository-level (no probe). ------
        if broad:
            return TaskState(
                difficulty=3, scope_files=4, risk="high", confidence=0.8,
                probed=False, hits=None,
                rationale="broad-scope verbs signal a repository-level change",
            )

        # -- Ambiguous: spend one cheap probe to count literal occurrences. ---
        hits = env.search(task.symbol)
        n_hits = len(hits)
        if n_hits <= 1:
            diff, scope, risk, conf = 1, 1, "low", 0.75
            why = f"single literal occurrence ({n_hits} file)"
        elif n_hits <= 3:
            diff, scope, risk, conf = 2, n_hits, "medium", 0.6
            why = f"{n_hits} literal occurrences, no broad cues"
        else:
            diff, scope, risk, conf = 3, n_hits, "high", 0.7
            why = f"{n_hits} literal occurrences across files"

        # Localized wording lowers confidence when hits suggest cross-file work
        # (this is the deceptive case: looks local, may hide indirect coupling).
        if local and diff >= 2:
            conf = min(conf, 0.5)
            why += "; localized wording conflicts with multi-file hits"

        return TaskState(
            difficulty=diff, scope_files=scope, risk=risk, confidence=conf,
            probed=True, hits=hits, rationale=why,
        )
