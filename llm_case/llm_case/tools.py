"""Tool schemas exposed to the model + a dispatcher that runs them for real.

The same six tools are offered to every policy and every backend.  The
dispatcher executes a tool call against a real :class:`~llm_case.workspace.Workspace`
and charges the real cost (latency, one tool call, and -- for a full file read --
one newly-inspected file) to the :class:`~llm_case.accounting.Ledger`.  It never
charges tokens: those are added from the provider's real usage on each model
turn, so the token axis stays a genuine measurement (see :mod:`llm_case.agent`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .accounting import CostVector, Ledger
from .workspace import Workspace

# ---------------------------------------------------------------------------
# Provider-agnostic tool specifications
# ---------------------------------------------------------------------------
TOOLS: List[Dict[str, Any]] = [
    {
        "name": "list_dir",
        "description": "List the files and subdirectories directly under a directory.",
        "schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string",
                         "description": "Directory path relative to the repo root. Defaults to '.'."},
            },
            "required": [],
        },
    },
    {
        "name": "grep",
        "description": "Search the whole repository for an exact literal string and "
                       "return the files that contain it (with match counts).",
        "schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Literal string to search for."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a file's full contents into context. This pulls the "
                       "whole file into context and is the main source of token cost.",
        "schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the repo root."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace an exact substring in a file. old_str must appear "
                       "verbatim exactly once; the whole occurrence is replaced by new_str.",
        "schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the repo root."},
                "old_str": {"type": "string", "description": "Exact substring to replace (must be unique)."},
                "new_str": {"type": "string", "description": "Replacement text."},
            },
            "required": ["path", "old_str", "new_str"],
        },
    },
    {
        "name": "run_tests",
        "description": "Run the repository's test suite (pytest) and return the result.",
        "schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "finish",
        "description": "Declare the task complete and stop. Only call this after run_tests passes.",
        "schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "One-line summary of the change made."},
            },
            "required": [],
        },
    },
]

TOOL_NAMES = {t["name"] for t in TOOLS}


def to_anthropic_tools() -> List[Dict[str, Any]]:
    return [{"name": t["name"], "description": t["description"],
             "input_schema": t["schema"]} for t in TOOLS]


def to_openai_tools() -> List[Dict[str, Any]]:
    return [{"type": "function",
             "function": {"name": t["name"], "description": t["description"],
                          "parameters": t["schema"]}} for t in TOOLS]


def dispatch(name: str, args: Dict[str, Any], ws: Workspace,
             ledger: Ledger) -> Tuple[str, bool, str]:
    """Execute one tool call. Returns (observation, is_finish, finish_summary)."""
    args = args or {}
    if name == "finish":
        summary = str(args.get("summary", ""))
        ledger.record("finish", CostVector(latency=0.0, tool_calls=1))
        return (f"finished: {summary}", True, summary)

    if name == "list_dir":
        outcome = ws.list_dir(str(args.get("path", ".")))
    elif name == "grep":
        outcome = ws.grep(str(args.get("pattern", "")))
    elif name == "read_file":
        outcome = ws.read_file(str(args.get("path", "")))
    elif name == "edit_file":
        outcome = ws.edit_file(str(args.get("path", "")),
                               str(args.get("old_str", "")),
                               str(args.get("new_str", "")))
    elif name == "run_tests":
        outcome = ws.run_tests()
    else:
        ledger.record("unknown_tool", CostVector(tool_calls=1))
        return (f"error: unknown tool '{name}'", False, "")

    cv = CostVector(
        latency=outcome.latency,
        tool_calls=1,
        files=1 if outcome.inspected_new_file else 0,
    )
    ledger.record(name, cv)
    return (outcome.observation, False, "")
