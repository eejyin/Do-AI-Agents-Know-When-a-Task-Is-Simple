"""A deterministic, cost-instrumented simulation of an agent's workspace.

The environment is a small in-memory repository plus a fixed catalogue of the
tools a coding agent typically has: ``list_dir``, ``search`` (grep),
``read_range`` (partial file read), ``inspect_file`` (full file read),
``dependency_trace`` (follow imports), ``edit``, ``reason`` and ``verify``.

Every tool call is charged against a :class:`~e3.costs.Ledger` using the
:class:`~e3.costs.CostModel`.  Because the environment is deterministic, the
*only* thing that varies between agent policies is **which** tools they call and
**how many** -- i.e. their execution and cognitive overhead -- not their raw
capability to perform the underlying edit.  This isolates the phenomenon the
paper studies: redundant context gathering on simple tasks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Set

from .costs import CostModel, CostVector, Ledger


def _tokens(text: str) -> int:
    """Rough token count: ~4 characters per token."""
    return max(1, math.ceil(len(text) / 4))


@dataclass
class Repository:
    """Files plus an import graph used for dependency tracing."""

    files: Dict[str, str]
    import_graph: Dict[str, List[str]] = field(default_factory=dict)

    def clone(self) -> "Repository":
        return Repository(dict(self.files), {k: list(v) for k, v in self.import_graph.items()})

    def dirs(self) -> Dict[str, List[str]]:
        """Map every directory to its immediate children (files and subdirs)."""
        tree: Dict[str, Set[str]] = {}
        for path in self.files:
            parts = path.split("/")
            for i in range(len(parts)):
                parent = "/".join(parts[:i]) or "."
                child = "/".join(parts[: i + 1])
                tree.setdefault(parent, set()).add(child)
        return {k: sorted(v) for k, v in tree.items()}


class Environment:
    """Cost-charging wrapper around a :class:`Repository`."""

    def __init__(self, repo: Repository, model: CostModel | None = None):
        self.repo = repo.clone()
        self.model = model or CostModel()
        self.ledger = Ledger()
        self.observed_files: Set[str] = set()   # any content seen (search/read/inspect)
        self.inspected_files: Set[str] = set()   # fully read into context

    # -- internal ----------------------------------------------------------
    def _charge(self, action: str, cv: CostVector):
        self.ledger.record(action, cv)

    # -- tools -------------------------------------------------------------
    def list_dir(self, path: str = ".") -> List[str]:
        children = self.repo.dirs().get(path, [])
        self._charge("list_dir", CostVector(latency=0.3, tokens=15 + 3 * len(children), tool_calls=1))
        return children

    def search(self, pattern: str) -> Dict[str, int]:
        hits = {p: c.count(pattern) for p, c in self.repo.files.items() if pattern in c}
        self.observed_files.update(hits)
        self._charge("search", CostVector(latency=0.8, tokens=25 + 5 * len(hits), tool_calls=1))
        return hits

    def read_range(self, path: str, approx_chars: int = 300) -> str:
        content = self.repo.files.get(path, "")
        snippet = content[:approx_chars]
        self.observed_files.add(path)
        self._charge("read_range", CostVector(latency=0.4, tokens=_tokens(snippet), tool_calls=1))
        return snippet

    def inspect_file(self, path: str) -> str:
        content = self.repo.files.get(path, "")
        self.observed_files.add(path)
        self.inspected_files.add(path)
        # Each full load pulls a file into context => one `file` cost event.
        self._charge("inspect_file", CostVector(latency=0.6, tokens=_tokens(content), tool_calls=1, files=1))
        return content

    def dependency_trace(self, homes) -> List[str]:
        """Return files that import one of ``homes`` (one hop up the import graph).

        ``homes`` is the set of files the agent already knows reference the
        symbol (e.g. its search hits).  Passing them in explicitly keeps the
        trace robust even after some occurrences have already been renamed.
        """
        home_set = set(homes)
        importers = [
            f for f, deps in self.repo.import_graph.items()
            if any(dep in home_set for dep in deps)
        ]
        self.observed_files.update(importers)
        self._charge("dependency_trace", CostVector(latency=1.2, tokens=60 + 4 * len(importers), tool_calls=1))
        return sorted(importers)

    def edit(self, path: str, old: str, new: str) -> bool:
        content = self.repo.files.get(path, "")
        ok = old in content
        if ok:
            # Renaming a symbol updates every occurrence in the file in one edit.
            self.repo.files[path] = content.replace(old, new)
        self._charge(
            "edit",
            CostVector(latency=0.7, tokens=30 + _tokens(old + new), tool_calls=1),
        )
        return ok

    def reason(self, tokens: int) -> None:
        self._charge("reason", CostVector(latency=tokens / 400.0, tokens=tokens, tool_calls=0))

    def verify(self, checker: Callable[[Dict[str, str]], bool], heavy: bool = False) -> bool:
        if heavy:
            cv = CostVector(latency=3.0, tokens=60, tool_calls=1)   # runs the test suite
        else:
            cv = CostVector(latency=0.5, tokens=40, tool_calls=1)   # local re-read / assertion
        self._charge("verify_heavy" if heavy else "verify", cv)
        return checker(self.repo.files)

    # -- accounting --------------------------------------------------------
    def total_cost_vector(self) -> CostVector:
        return self.ledger.total()

    def scalar_cost(self) -> float:
        return self.model.scalar(self.ledger.total())
