"""Task schema for the Minimum-Sufficient-Execution benchmark (MSE-Bench).

A task bundles (i) a factory that produces a fresh :class:`Repository`, (ii) the
set of edit *sites* that constitute the correct change, (iii) an acceptance
``checker`` the agent can run, and (iv) an *oracle* trajectory that realises the
minimum-sufficient path.  The oracle is what defines ``C_min`` for the task: it
performs exactly the actions a knowledgeable engineer would, no more.

Sites come in two kinds:

* ``direct``   -- the edit location contains the searched ``symbol`` literally,
  so a single ``search`` reveals it;
* ``indirect`` -- the edit location does *not* contain the symbol (an alias,
  re-export or wrapper).  It can only be found by ``dependency_trace`` (follow
  imports) or by inspecting the file outright.  Indirect sites are what make a
  task genuinely repository-level rather than a keyword replace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List

from .environment import Environment, Repository


@dataclass
class Site:
    file: str
    old: str
    new: str
    kind: str = "direct"   # "direct" | "indirect"


@dataclass
class Task:
    task_id: str
    level: int                      # ground-truth complexity level 1/2/3
    instruction: str
    symbol: str                     # literal token that locates the direct sites
    sites: List[Site]
    make_repo: Callable[[], Repository]
    tags: List[str] = field(default_factory=list)

    # -- acceptance check --------------------------------------------------
    def checker(self, files: Dict[str, str]) -> bool:
        for s in self.sites:
            if s.new not in files.get(s.file, ""):
                return False
            if s.old in files.get(s.file, ""):
                return False
        return True

    # -- oracle (minimum-sufficient) trajectory ----------------------------
    def oracle(self, env: Environment) -> bool:
        """Run the shortest reliable trajectory; used to compute C_min."""
        hits = {}
        if self.level >= 2:
            hits = env.search(self.symbol)
        if self.level >= 3:
            env.dependency_trace(hits)
        for s in self.sites:
            env.read_range(s.file, approx_chars=200)
            env.edit(s.file, s.old, s.new)
        return env.verify(self.checker, heavy=(self.level >= 3))

    def oracle_cost(self, model=None) -> float:
        env = Environment(self.make_repo(), model)
        self.oracle(env)
        return env.scalar_cost()

    def oracle_env(self, model=None) -> Environment:
        env = Environment(self.make_repo(), model)
        self.oracle(env)
        return env
