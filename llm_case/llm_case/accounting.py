"""Real cost accounting for LLM-agent trajectories.

This mirrors :mod:`e3.costs` *exactly* in its weights and scalarisation so that
the ACRR numbers are directly comparable to the simulated study -- the only
difference is that here every component is **measured from a real run** instead
of charged by a deterministic table:

* ``latency``  -- wall-clock seconds (real API round-trips + real tool exec),
* ``tokens``   -- **real** prompt+completion tokens from the provider usage API,
* ``tool_calls`` -- number of tool invocations the model actually issued,
* ``files``    -- number of *distinct* files the model pulled fully into context.

The scalar cost is the same linear form used throughout the paper::

    C = alpha * latency + beta * tokens + gamma * tool_calls + delta * files

with the same defaults as :class:`e3.costs.CostModel`.  Every experiment also
reports the raw axes (and the real input/output token split) so results never
hinge on a particular weighting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class CostVector:
    """Additive resource usage of one or more actions.

    ``in_tokens`` / ``out_tokens`` are kept separately for transparency; the
    scalar cost only ever uses their sum (``tokens``), matching ``e3``.
    """

    latency: float = 0.0
    tokens: int = 0
    tool_calls: int = 0
    files: int = 0
    in_tokens: int = 0
    out_tokens: int = 0

    def __add__(self, other: "CostVector") -> "CostVector":
        return CostVector(
            latency=self.latency + other.latency,
            tokens=self.tokens + other.tokens,
            tool_calls=self.tool_calls + other.tool_calls,
            files=self.files + other.files,
            in_tokens=self.in_tokens + other.in_tokens,
            out_tokens=self.out_tokens + other.out_tokens,
        )

    def as_dict(self) -> dict:
        return {
            "latency": self.latency,
            "tokens": self.tokens,
            "tool_calls": self.tool_calls,
            "files": self.files,
            "in_tokens": self.in_tokens,
            "out_tokens": self.out_tokens,
        }


@dataclass
class CostModel:
    """Scalarises a :class:`CostVector`.

    Defaults are identical to :class:`e3.costs.CostModel`.  ``delta`` (per
    fully-inspected file) is deliberately the largest weight: pulling an
    irrelevant file into context is the canonical unit of "cognitive
    redundancy" the paper studies.
    """

    alpha: float = 1.0    # per second of latency
    beta: float = 0.02    # per token
    gamma: float = 0.5    # per tool call
    delta: float = 1.5    # per distinct file inspected

    def scalar(self, cv: CostVector) -> float:
        return (
            self.alpha * cv.latency
            + self.beta * cv.tokens
            + self.gamma * cv.tool_calls
            + self.delta * cv.files
        )


@dataclass
class Ledger:
    """Ordered record of every action and its cost.

    Each entry is ``(action_name, CostVector)``.  ``action_name`` is one of the
    tool names (``grep``, ``read_file``, ``edit_file``, ``run_tests``, ...) or
    ``llm`` for a model turn (whose cost carries the real token usage and the
    round-trip latency).
    """

    entries: List[Tuple[str, CostVector]] = field(default_factory=list)

    def record(self, action: str, cv: CostVector) -> None:
        self.entries.append((action, cv))

    def total(self) -> CostVector:
        total = CostVector()
        for _, cv in self.entries:
            total = total + cv
        return total

    def action_count(self) -> int:
        return len(self.entries)

    def tool_call_count(self) -> int:
        return sum(1 for name, _ in self.entries if name != "llm")

    def llm_turn_count(self) -> int:
        return sum(1 for name, _ in self.entries if name == "llm")
