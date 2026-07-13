"""Cost model for agent execution trajectories.

An agent trajectory is a sequence of tool calls.  Every tool call emits a
:class:`CostVector` with four additive components that mirror the axes an
engineer actually cares about when watching an agent work:

* ``latency``  -- wall-clock seconds the action takes,
* ``tokens``   -- reasoning / context tokens the action consumes,
* ``tool_calls`` -- number of discrete tool invocations,
* ``files``    -- number of *distinct* files pulled fully into context.

The scalar cost used throughout the paper is

    C = alpha * latency + beta * tokens + gamma * tool_calls + delta * files

The four weights make the axes commensurable.  Their defaults are documented
in :class:`CostModel`; every experiment reports the raw components as well so
that results do not hinge on a particular weighting.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CostVector:
    """Additive resource usage of one or more actions."""

    latency: float = 0.0
    tokens: int = 0
    tool_calls: int = 0
    files: int = 0

    def __add__(self, other: "CostVector") -> "CostVector":
        return CostVector(
            latency=self.latency + other.latency,
            tokens=self.tokens + other.tokens,
            tool_calls=self.tool_calls + other.tool_calls,
            files=self.files + other.files,
        )

    def as_dict(self) -> dict:
        return {
            "latency": self.latency,
            "tokens": self.tokens,
            "tool_calls": self.tool_calls,
            "files": self.files,
        }


@dataclass
class CostModel:
    """Scalarises a :class:`CostVector`.

    Defaults are chosen so that each of the four axes contributes a comparable
    amount to the cost of a *typical* minimal edit, avoiding any single term
    dominating.  ``delta`` (per fully-inspected file) is deliberately the
    largest weight: pulling an irrelevant file into context is the canonical
    unit of "cognitive redundancy" that this paper studies.
    """

    alpha: float = 1.0    # per second of latency
    beta: float = 0.02    # per token (hundreds of tokens ~ O(1) cost)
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
    """Ordered record of every action and its cost."""

    entries: list = field(default_factory=list)  # (action_name, CostVector)

    def record(self, action: str, cv: CostVector) -> None:
        self.entries.append((action, cv))

    def total(self) -> CostVector:
        total = CostVector()
        for _, cv in self.entries:
            total = total + cv
        return total

    def action_count(self) -> int:
        return len(self.entries)

    def running_totals(self):
        """Yield the cumulative :class:`CostVector` after each recorded action.

        This turns the flat ledger into a *trajectory* -- the resource an agent
        has spent after every step -- which is what makes redundancy visible as
        it accumulates (a full-tree reader's curve climbs relentlessly, a
        minimum-sufficient path's stays almost flat).
        """
        running = CostVector()
        for action, cv in self.entries:
            running = running + cv
            yield action, running

    def cost_trace(self, model: "CostModel"):
        """Cumulative *scalar* cost after each action, as a list of floats.

        The trace always starts at ``0.0`` (before any action) so it can be
        plotted as a step curve from the origin.
        """
        trace = [0.0]
        for _, running in self.running_totals():
            trace.append(model.scalar(running))
        return trace

    def files_trace(self):
        """Cumulative count of fully-inspected files after each action."""
        trace = [0]
        for _, running in self.running_totals():
            trace.append(running.files)
        return trace
