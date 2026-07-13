"""Interactive in-the-loop driver: a model (or person) acts as the agent.

This is how the *Copilot-Claude* runs are produced: the harness cannot call the
Copilot chat model from a Python subprocess (VS Code's LM API is extension-only),
so the model in the loop is driven here through stdin/stdout.

Protocol (one JSON object per line on stdin):
    {"text": "...brief reasoning...",
     "tool_calls": [{"name": "read_file", "args": {"path": "toml/__init__.py"}}]}

The driver executes the tool calls against a real working copy, prints each
observation, and re-prints the running context so the driver can decide the next
turn. On ``finish`` it grades the produced code with real ``pytest`` and appends
a row to ``results/claude/claude_runs.csv``.

Accounting matches the automated backends: files, tool_calls and success are
measured identically; the token axis is charged the full context re-sent each
turn plus the response (``~4`` chars/token), mirroring how a provider counts
prompt+completion, so it is comparable to the OpenAI runs (with the caveat that
these are experimenter-in-the-loop, single-model, and small-N -- stated in the
paper).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_case.accounting import CostModel, CostVector, Ledger   # noqa: E402
from llm_case.prompts import POLICIES, task_prompt              # noqa: E402
from llm_case.tools import TOOLS, dispatch                      # noqa: E402
from llm_case.tasks import get_tasks                            # noqa: E402
from llm_case.workspace import Workspace                        # noqa: E402


def toks(s: str) -> int:
    return max(1, math.ceil(len(s) / 4))


def render_tools() -> str:
    out = []
    for t in TOOLS:
        params = ", ".join(t["schema"]["properties"])
        out.append(f"- {t['name']}({params}): {t['description']}")
    return "\n".join(out)


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: manual_drive.py <task_id> <policy>")
        return
    task_id, policy = sys.argv[1], sys.argv[2]
    task = get_tasks([task_id])[0]
    system = POLICIES[policy]
    model = CostModel()
    ws = Workspace(task.template_dir)
    ledger = Ledger()

    system_and_tools = system + "\n\nTOOLS:\n" + render_tools()
    first_user = task_prompt(task.instruction)
    history = ["USER:\n" + first_user]

    print(f"@@@ RUN task={task_id} policy={policy} @@@")
    print("=== SYSTEM+TOOLS ===")
    print(system_and_tools)
    print("=== TASK ===")
    print(first_user)
    print('=== reply one JSON line: {"text":"..","tool_calls":[{"name":"..","args":{..}}]} ; '
          'call finish when tests pass ===')
    sys.stdout.flush()

    finished = False
    step = 0
    while step < 26:
        step += 1
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            step -= 1
            continue
        try:
            action = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"@@@ BADJSON: {e} @@@")
            sys.stdout.flush()
            step -= 1
            continue

        context = system_and_tools + "\n" + "\n".join(history)
        in_tok = toks(context)
        text = action.get("text", "")
        calls = action.get("tool_calls", []) or []
        out_tok = toks(text) + 24 * len(calls)
        ledger.record("llm", CostVector(latency=0.0, tokens=in_tok + out_tok,
                                        in_tokens=in_tok, out_tokens=out_tok))
        history.append("ASSISTANT:\n" + text + "\n" + json.dumps(calls))

        if not calls:
            print("@@@ no tool_calls; provide one or call finish @@@")
            sys.stdout.flush()
            continue

        for c in calls:
            obs, is_finish, _summary = dispatch(c.get("name", ""), c.get("args", {}), ws, ledger)
            history.append(f"TOOL[{c.get('name','')}]:\n{obs}")
            print(f"=== OBS[{c.get('name','')}] ===")
            print(obs)
            if is_finish:
                finished = True
        sys.stdout.flush()
        if finished:
            break

    ok, _ = task.grade(ws.repo)
    total = ledger.total()
    result = {
        "model": "claude-copilot", "policy": policy, "task_id": task_id,
        "level": task.level, "success": int(ok), "tokens": total.tokens,
        "in_tokens": total.in_tokens, "out_tokens": total.out_tokens,
        "tool_calls": total.tool_calls, "files": total.files,
        "scalar_cost": round(model.scalar(total), 3),
        "n_llm_turns": ledger.llm_turn_count(), "steps": step,
        "stop": "finish" if finished else "max",
    }
    print("=== RESULT ===")
    print(json.dumps(result))
    out_dir = ROOT / "results" / "claude"
    out_dir.mkdir(parents=True, exist_ok=True)
    csvp = out_dir / "claude_runs.csv"
    new = not csvp.exists()
    with open(csvp, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(result.keys()))
        if new:
            w.writeheader()
        w.writerow(result)
    print(f"=== appended to {csvp} ===")
    ws.cleanup()


if __name__ == "__main__":
    main()
