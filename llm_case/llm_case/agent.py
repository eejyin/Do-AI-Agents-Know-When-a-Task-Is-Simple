"""The real agent loop.

A model (via any :class:`~llm_case.llm_client.Backend`) drives the real tools to
edit a real working copy of a task repository. Every model turn's real token
usage and latency are charged to the ledger; every tool call charges its real
latency, one tool call, and -- for a fresh full read -- one inspected file. When
the loop ends, success is decided by the task's hidden acceptance test run
against the produced code, never by anything the model claims.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .accounting import CostModel, CostVector, Ledger
from .llm_client import Backend, PendingManualTurn
from .prompts import task_prompt
from .tasks import LLMTask
from .tools import dispatch
from .workspace import Workspace


@dataclass
class RunResult:
    policy: str
    task_id: str
    level: int
    backend: str
    model: str
    success: bool
    latency: float
    tokens: int
    in_tokens: int
    out_tokens: int
    tool_calls: int
    files: int
    scalar_cost: float
    n_llm_turns: int
    n_actions: int
    steps: int
    stop_reason: str
    error: Optional[str] = None
    transcript: list = field(default_factory=list, repr=False, compare=False)


def run_agent(task: LLMTask, policy_name: str, system: str, backend: Backend,
              model_name: str, max_steps: int = 16, max_nudges: int = 2,
              cost_model: Optional[CostModel] = None,
              keep_ws: bool = False) -> RunResult:
    cost_model = cost_model or CostModel()
    ws = Workspace(task.template_dir, keep=keep_ws)
    ledger = Ledger()
    transcript: list = []
    backend.start(task_prompt(task.instruction))
    finished = False
    stop_reason = "max_steps"
    error: Optional[str] = None
    nudges = 0
    step = 0

    try:
        for step in range(1, max_steps + 1):
            try:
                turn = backend.assistant_turn()
            except PendingManualTurn:
                raise
            except Exception as e:  # noqa: BLE001 - surface provider failures as a run
                error = f"backend error: {e}"
                stop_reason = "error"
                break

            ledger.record("llm", CostVector(
                latency=turn.latency, tokens=turn.in_tokens + turn.out_tokens,
                in_tokens=turn.in_tokens, out_tokens=turn.out_tokens))
            if turn.text:
                transcript.append({"role": "assistant", "text": turn.text})

            if not turn.tool_calls:
                if nudges < max_nudges:
                    nudges += 1
                    backend.submit_user(
                        "Continue using the tools. Make the edit, call run_tests(), "
                        "and call finish() once the tests pass.")
                    continue
                stop_reason = "no_tool"
                break

            results = []
            for call in turn.tool_calls:
                obs, is_finish, _summary = dispatch(call.name, call.args, ws, ledger)
                transcript.append({"role": "tool", "name": call.name,
                                   "args": call.args, "obs": obs[:2000]})
                results.append((call.id, obs))
                if is_finish:
                    finished = True
                    stop_reason = "finish"
            backend.submit_tool_results(results)
            if finished:
                break

        # Authoritative, hidden grading of the produced code.
        try:
            success, _ = task.grade(ws.repo)
        except Exception as e:  # noqa: BLE001
            success = False
            error = (error + "; " if error else "") + f"grade error: {e}"

        total = ledger.total()
        result = RunResult(
            policy=policy_name, task_id=task.task_id, level=task.level,
            backend=getattr(backend, "name", "?"), model=model_name,
            success=success, latency=round(total.latency, 3), tokens=total.tokens,
            in_tokens=total.in_tokens, out_tokens=total.out_tokens,
            tool_calls=total.tool_calls, files=total.files,
            scalar_cost=round(cost_model.scalar(total), 3),
            n_llm_turns=ledger.llm_turn_count(), n_actions=ledger.action_count(),
            steps=step, stop_reason=stop_reason, error=error,
            transcript=transcript)
        if not keep_ws:
            ws.cleanup()
        return result
    except PendingManualTurn:
        # Leave the workspace in place so the run can be resumed.
        raise
    except Exception:
        if not keep_ws:
            ws.cleanup()
        raise
