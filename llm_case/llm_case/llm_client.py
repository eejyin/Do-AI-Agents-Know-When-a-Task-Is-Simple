"""Unified LLM backends with real token accounting.

Every backend takes a fixed ``system`` prompt (the policy) and the shared tool
set, maintains the provider-specific message history internally, and exposes a
uniform three-method protocol used by :mod:`llm_case.agent`::

    backend.start(user_text)                 # seed the first user message
    turn = backend.assistant_turn()          # one model call -> text + tool calls + usage
    backend.submit_tool_results([(id, obs)]) # feed tool observations back

``Turn.in_tokens`` / ``out_tokens`` come from the provider's own usage API, so
the token cost is a real measurement, not an estimate.

Supported backends:

* :class:`AnthropicBackend`  -- native Anthropic Messages + tool use.
* :class:`OpenAIBackend`     -- OpenAI Chat Completions + function calling.
* :class:`OpenAICompatibleBackend` -- any OpenAI-compatible endpoint via
  ``base_url`` (e.g. a proxied Claude / local server).
* :class:`ManualBackend`     -- a file-based, human-in-the-loop backend so a
  trajectory can be driven by a model (or person) turn by turn without an API
  key. Used only for a demonstration run; it still records real tool/file costs.

The heavy SDKs are imported lazily so this module imports fine without them.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import tools as _tools


# ---------------------------------------------------------------------------
# Common data types
# ---------------------------------------------------------------------------
@dataclass
class ToolCall:
    id: str
    name: str
    args: Dict[str, Any]


@dataclass
class Turn:
    text: str
    tool_calls: List[ToolCall]
    in_tokens: int
    out_tokens: int
    latency: float
    stop_reason: str = ""


class PendingManualTurn(Exception):
    """Raised by :class:`ManualBackend` when it needs a response file written."""

    def __init__(self, prompt_path: Path, response_path: Path):
        self.prompt_path = prompt_path
        self.response_path = response_path
        super().__init__(
            f"manual turn required: fill {response_path.name} "
            f"(prompt written to {prompt_path.name})")


class Backend:
    """Abstract backend interface."""

    name = "backend"
    model = ""

    def start(self, user_text: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def assistant_turn(self) -> Turn:  # pragma: no cover - interface
        raise NotImplementedError

    def submit_tool_results(self, results: List[Tuple[str, str]]) -> None:  # pragma: no cover
        raise NotImplementedError

    def submit_user(self, text: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError


def _retry(fn, tries: int = 4, base: float = 2.0):
    """Retry a provider call on transient (rate-limit / overloaded) errors."""
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - provider-specific error hierarchy
            msg = str(e).lower()
            transient = any(k in msg for k in
                            ("rate limit", "overloaded", "429", "529", "timeout",
                             "temporarily", "connection", "apiconnection",
                             "econnreset", "reset by peer", "server error", "503"))
            last = e
            if not transient or i == tries - 1:
                raise
            time.sleep(base * (2 ** i))
    raise last  # pragma: no cover


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------
class AnthropicBackend(Backend):
    name = "anthropic"

    def __init__(self, model: str, system: str, max_tokens: int = 4096,
                 api_key: Optional[str] = None):
        import anthropic  # lazy
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=(api_key or os.environ.get("ANTHROPIC_API_KEY") or "").strip())
        self.model = model
        self.system = system
        self.max_tokens = max_tokens
        self.tools = _tools.to_anthropic_tools()
        self.messages: List[Dict[str, Any]] = []

    def start(self, user_text: str) -> None:
        self.messages.append({"role": "user", "content": user_text})

    def assistant_turn(self) -> Turn:
        t0 = time.perf_counter()
        resp = _retry(lambda: self.client.messages.create(
            model=self.model, system=self.system, tools=self.tools,
            max_tokens=self.max_tokens, messages=self.messages,
        ))
        latency = time.perf_counter() - t0
        # Persist the assistant message verbatim so tool_use ids line up.
        self.messages.append({"role": "assistant", "content": resp.content})
        text_parts, calls = [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name,
                                      args=dict(block.input or {})))
        return Turn(
            text="\n".join(text_parts).strip(),
            tool_calls=calls,
            in_tokens=int(resp.usage.input_tokens),
            out_tokens=int(resp.usage.output_tokens),
            latency=latency,
            stop_reason=resp.stop_reason or "",
        )

    def submit_tool_results(self, results: List[Tuple[str, str]]) -> None:
        content = [{"type": "tool_result", "tool_use_id": cid, "content": obs}
                   for cid, obs in results]
        self.messages.append({"role": "user", "content": content})

    def submit_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


# ---------------------------------------------------------------------------
# OpenAI (and OpenAI-compatible)
# ---------------------------------------------------------------------------
class OpenAIBackend(Backend):
    name = "openai"

    def __init__(self, model: str, system: str, max_tokens: int = 4096,
                 api_key: Optional[str] = None, base_url: Optional[str] = None):
        import openai  # lazy
        self._openai = openai
        kwargs: Dict[str, Any] = {"api_key": (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = openai.OpenAI(**kwargs)
        self.model = model
        self.system = system
        self.max_tokens = max_tokens
        self.tools = _tools.to_openai_tools()
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]

    def start(self, user_text: str) -> None:
        self.messages.append({"role": "user", "content": user_text})

    def assistant_turn(self) -> Turn:
        t0 = time.perf_counter()
        resp = _retry(lambda: self.client.chat.completions.create(
            model=self.model, messages=self.messages, tools=self.tools,
            tool_choice="auto", max_tokens=self.max_tokens,
        ))
        latency = time.perf_counter() - t0
        msg = resp.choices[0].message
        # Persist the assistant message (with any tool_calls) for the next round.
        self.messages.append(msg.model_dump(exclude_none=True))
        calls = []
        for tc in (msg.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args))
        usage = resp.usage
        return Turn(
            text=(msg.content or "").strip(),
            tool_calls=calls,
            in_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            out_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            latency=latency,
            stop_reason=resp.choices[0].finish_reason or "",
        )

    def submit_tool_results(self, results: List[Tuple[str, str]]) -> None:
        for cid, obs in results:
            self.messages.append({"role": "tool", "tool_call_id": cid, "content": obs})

    def submit_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


class OpenAICompatibleBackend(OpenAIBackend):
    """OpenAI-compatible endpoint (custom ``base_url``); e.g. a proxied Claude."""

    name = "openai_compatible"

    def __init__(self, model: str, system: str, max_tokens: int = 4096,
                 api_key: Optional[str] = None, base_url: Optional[str] = None):
        super().__init__(model, system, max_tokens,
                         api_key=api_key or os.environ.get("LLM_API_KEY")
                         or os.environ.get("OPENAI_API_KEY"),
                         base_url=base_url or os.environ.get("LLM_BASE_URL"))


# ---------------------------------------------------------------------------
# OpenAI via a plain-chat JSON text protocol (no native tool-calling)
# ---------------------------------------------------------------------------
_TEXT_PROTOCOL = """

RESPONSE FORMAT: reply with ONLY a single JSON object (no prose, no code
fences) with exactly these keys:
  "thought": a brief string explaining your next action,
  "tool": one of "list_dir", "grep", "read_file", "edit_file", "run_tests", "finish",
  "args": an object holding that tool's arguments, e.g. {"path": "toml/x.py"},
          {"pattern": "Foo"}, {"path": "..", "old_str": "..", "new_str": ".."},
          {} for run_tests, or {"summary": ".."} for finish.
Issue EXACTLY ONE tool per response. After an edit, call run_tests, and once the
tests pass, call finish.
"""


class OpenAITextBackend(Backend):
    """OpenAI via plain chat + a JSON text protocol (no native tool-calling).

    Some managed networks stall or drop the native function-calling request
    (its tool-schema payload is inspected by a proxy), while ordinary chat
    completions go through fine. This backend therefore avoids the ``tools=``
    field entirely: it asks for a JSON object (``response_format=json_object``)
    describing a single tool call and parses it. Behaviour is otherwise
    identical, so the agent loop is unchanged.
    """

    name = "openai_text"

    def __init__(self, model: str, system: str, max_tokens: int = 4096,
                 api_key: Optional[str] = None, base_url: Optional[str] = None):
        import openai  # lazy
        kwargs: Dict[str, Any] = {"api_key": (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = openai.OpenAI(**kwargs)
        self.model = model
        self.system = system + _TEXT_PROTOCOL
        self.max_tokens = max_tokens
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system}]
        self._n = 0

    def start(self, user_text: str) -> None:
        self.messages.append({"role": "user", "content": user_text})

    def assistant_turn(self) -> Turn:
        t0 = time.perf_counter()
        resp = _retry(lambda: self.client.chat.completions.create(
            model=self.model, messages=self.messages, max_tokens=self.max_tokens,
            response_format={"type": "json_object"}, temperature=0))
        latency = time.perf_counter() - t0
        msg = resp.choices[0].message
        content = msg.content or "{}"
        self.messages.append({"role": "assistant", "content": content})
        self._n += 1
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            data = {}
        calls = []
        tool = data.get("tool")
        if tool:
            calls.append(ToolCall(id=f"call_{self._n}", name=str(tool),
                                  args=data.get("args", {}) or {}))
        usage = resp.usage
        return Turn(
            text=str(data.get("thought", "")), tool_calls=calls,
            in_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            out_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            latency=latency, stop_reason="tool" if calls else "stop")

    def submit_tool_results(self, results: List[Tuple[str, str]]) -> None:
        for _cid, obs in results:
            self.messages.append({"role": "user", "content": "OBSERVATION:\n" + obs})

    def submit_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


# ---------------------------------------------------------------------------
# Manual / human-in-the-loop (no API key required)
# ---------------------------------------------------------------------------
class ManualBackend(Backend):
    """Drive a trajectory turn-by-turn through files on disk.

    On each :meth:`assistant_turn` it renders the full prompt (system + history +
    tool catalogue) to ``<io_dir>/stepNN_prompt.md`` and expects the next action
    in ``<io_dir>/stepNN_response.json`` with the shape::

        {"text": "...reasoning...",
         "tool_calls": [{"name": "grep", "args": {"pattern": "loads"}}],
         "in_tokens": 1234, "out_tokens": 56}

    If the response file is missing it raises :class:`PendingManualTurn` so the
    caller can pause, let a model/person write the file, and resume. Token counts
    are whatever the driver records (e.g. copied from a chat UI's usage panel);
    tool/file/latency costs remain real.
    """

    name = "manual"

    def __init__(self, model: str, system: str, io_dir: str | Path):
        self.model = model
        self.system = system
        self.io_dir = Path(io_dir)
        self.io_dir.mkdir(parents=True, exist_ok=True)
        self.history: List[Dict[str, Any]] = []
        self.step = 0

    def start(self, user_text: str) -> None:
        self.history.append({"role": "user", "content": user_text})

    def _render_prompt(self) -> str:
        lines = ["# SYSTEM", self.system, "", "# TOOLS"]
        for t in _tools.TOOLS:
            lines.append(f"- {t['name']}{tuple(t['schema']['properties'])}: {t['description']}")
        lines.append("\n# CONVERSATION")
        for m in self.history:
            lines.append(f"\n## {m['role'].upper()}\n{m['content']}")
        lines.append(
            "\n# YOUR TURN\nWrite the response JSON to the matching "
            "stepNN_response.json file: {\"text\":..., \"tool_calls\":[{\"name\":...,"
            "\"args\":{...}}], \"in_tokens\":int, \"out_tokens\":int}.")
        return "\n".join(lines)

    def assistant_turn(self) -> Turn:
        self.step += 1
        prompt_path = self.io_dir / f"step{self.step:02d}_prompt.md"
        resp_path = self.io_dir / f"step{self.step:02d}_response.json"
        prompt_path.write_text(self._render_prompt(), encoding="utf-8")
        if not resp_path.exists():
            raise PendingManualTurn(prompt_path, resp_path)
        t0 = time.perf_counter()
        data = json.loads(resp_path.read_text(encoding="utf-8"))
        latency = time.perf_counter() - t0
        calls = [ToolCall(id=f"call_{self.step:02d}_{i}", name=c["name"],
                          args=c.get("args", {}))
                 for i, c in enumerate(data.get("tool_calls", []))]
        self.history.append({"role": "assistant",
                             "content": data.get("text", "") +
                             ("\n" + json.dumps(data.get("tool_calls", [])) if calls else "")})
        return Turn(
            text=data.get("text", ""), tool_calls=calls,
            in_tokens=int(data.get("in_tokens", 0)),
            out_tokens=int(data.get("out_tokens", 0)),
            latency=latency,
            stop_reason="tool_use" if calls else "end_turn",
        )

    def submit_tool_results(self, results: List[Tuple[str, str]]) -> None:
        for _cid, obs in results:
            self.history.append({"role": "tool", "content": obs})

    def submit_user(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def make_backend(kind: str, model: str, system: str, **kw) -> Backend:
    kind = kind.lower()
    if kind == "anthropic":
        return AnthropicBackend(model, system, **kw)
    if kind == "openai":
        return OpenAIBackend(model, system, **kw)
    if kind in ("openai_text", "openai-text", "text"):
        return OpenAITextBackend(model, system, **kw)
    if kind in ("compat", "openai_compatible", "openai-compatible"):
        return OpenAICompatibleBackend(model, system, **kw)
    if kind == "manual":
        return ManualBackend(model, system, **kw)
    raise ValueError(f"unknown backend '{kind}'")
