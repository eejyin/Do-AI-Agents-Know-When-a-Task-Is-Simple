"""Plumbing smoke test for the real-LLM case study -- runs WITHOUT any API key.

It proves the pipeline is real and self-consistent by exercising the actual
tools, the real vendored code, and the hidden graders -- with *no model* in the
loop (so nothing here is a scientific result; it only validates the harness):

  1. the pristine vendored repo passes its visible smoke tests;
  2. every task's *measured* oracle trajectory makes the hidden acceptance test
     pass (i.e. the gold edits and the grader agree on the real code);
  3. the pristine (unedited) repo *fails* every task's acceptance test (i.e. the
     grader actually discriminates -- it is not vacuously green);
  4. the file tools apply and reject edits correctly and the accounting is sane.

Exit code 0 means the harness is wired up correctly end to end.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_case.accounting import CostModel          # noqa: E402
from llm_case.agent import run_agent               # noqa: E402
from llm_case.llm_client import Backend, ToolCall, Turn   # noqa: E402
from llm_case.tasks import get_tasks               # noqa: E402
from llm_case.workspace import Workspace           # noqa: E402


class ScriptedBackend(Backend):
    """A canned, deterministic backend used ONLY to exercise the loop mechanics.

    It is not a model and produces no scientific result -- it merely replays a
    fixed sequence of tool calls so we can confirm the agent loop parses tool
    calls, dispatches them to the real tools, accounts cost, and grades the
    outcome. Real experiments use the provider backends in ``llm_client``.
    """

    name = "scripted"

    def __init__(self, turns):
        self._turns = turns
        self._i = 0

    def start(self, user_text):
        pass

    def assistant_turn(self):
        t = self._turns[self._i]
        self._i += 1
        return t

    def submit_tool_results(self, results):
        pass

    def submit_user(self, text):
        pass


class Checker:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, cond: bool, msg: str) -> None:
        status = "ok " if cond else "FAIL"
        if not cond:
            self.failures += 1
        print(f"  [{status}] {msg}")


def main() -> int:
    c = Checker()
    model = CostModel()
    tasks = get_tasks()
    print(f"Loaded {len(tasks)} tasks over the vendored `toml` repo.\n")

    print("1) pristine repo passes its visible smoke tests")
    with Workspace(tasks[0].template_dir) as ws:
        r = ws.run_tests()
        c.check(r.ok, f"pristine `pytest` is green ({r.observation.splitlines()[0]})")
        g = ws.grep(tasks[0].symbol)
        c.check(g.ok and "match" in g.observation.lower(), "grep finds the salient symbol")

    print("\n2) measured oracle satisfies acceptance; 3) pristine state fails it")
    for t in tasks:
        with Workspace(t.template_dir) as ws:
            ok, _ = t.grade(ws.repo)
            c.check(not ok, f"{t.task_id}: pristine FAILS acceptance (grader discriminates)")
        o = t.oracle(model)
        c.check(o.success, f"{t.task_id}: measured oracle PASSES acceptance")
        c.check(o.files == len(t.oracle_files),
                f"{t.task_id}: oracle inspected exactly {len(t.oracle_files)} file(s) "
                f"(got {o.files})")
        c.check(o.scalar_cost > 0 and o.tool_calls >= len(t.oracle_files) + 2,
                f"{t.task_id}: C_min={o.scalar_cost:.2f} "
                f"tool_calls={o.tool_calls} tokens={o.tokens}")

    print("\n4) file tools apply and reject edits correctly")
    with Workspace(tasks[0].template_dir) as ws:
        e = ws.edit_file("toml/__init__.py", '__version__ = "0.10.2"',
                         '__version__ = "0.10.3"')
        c.check(e.ok, "edit_file applies a unique replacement")
        bad = ws.edit_file("toml/__init__.py", "DOES_NOT_EXIST_TOKEN", "x")
        c.check(not bad.ok, "edit_file rejects a missing old_str")
        rd = ws.read_file("toml/__init__.py")
        c.check(rd.inspected_new_file, "read_file marks a newly inspected file")
        rd2 = ws.read_file("toml/__init__.py")
        c.check(not rd2.inspected_new_file, "re-reading the same file is not a new inspection")

    print("\n5) agent loop mechanics (scripted backend, no API)")
    task = get_tasks(["toml_L1_version"])[0]
    turns = [
        Turn("probe", [ToolCall("c1", "grep", {"pattern": "__version__"})], 120, 20, 0.1),
        Turn("read", [ToolCall("c2", "read_file", {"path": "toml/__init__.py"})], 200, 15, 0.1),
        Turn("edit", [ToolCall("c3", "edit_file", {
            "path": "toml/__init__.py",
            "old_str": '__version__ = "0.10.2"',
            "new_str": '__version__ = "0.10.3"'})], 150, 40, 0.1),
        Turn("test", [ToolCall("c4", "run_tests", {})], 100, 10, 0.1),
        Turn("done", [ToolCall("c5", "finish", {"summary": "bumped"})], 80, 8, 0.1),
    ]
    res = run_agent(task, "ScriptedSelfTest", "sys", ScriptedBackend(turns),
                    "scripted-model", max_steps=10, cost_model=model)
    c.check(res.success, "loop applies the edit and the run PASSES the hidden grader")
    c.check(res.stop_reason == "finish", "loop stops when the model calls finish()")
    c.check(res.files == 1, f"loop counts exactly 1 inspected file (got {res.files})")
    c.check(res.tool_calls == 5, f"loop counts 5 tool calls (got {res.tool_calls})")
    c.check(res.tokens == 743, f"loop sums real usage tokens = 743 (got {res.tokens})")
    c.check(res.n_llm_turns == 5, f"loop counts 5 model turns (got {res.n_llm_turns})")

    print()
    if c.failures:
        print(f"SMOKE TEST FAILED: {c.failures} check(s) failed.")
        return 1
    print("ALL SMOKE CHECKS PASSED -- the harness is real and self-consistent.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(2)
