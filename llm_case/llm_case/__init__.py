"""LLM_case: a *real-LLM* validation of the E3 redundancy phenomenon.

The companion package :mod:`e3` (next to this one) is a deterministic
*simulation*: its policies are hand-written functions, its benchmark is
synthetic, and its head-line reduction is measured against a mechanical
worst-case baseline (``MaxContextFirst`` reads every file by construction).

``LLM_case`` removes every one of those crutches:

* **A real LLM is in the loop.** Each policy is a *system prompt* handed to the
  same frontier model (Anthropic / OpenAI / any OpenAI-compatible endpoint).
  The model itself decides which tools to call and how much context to gather;
  nothing about the trajectory is hand-coded.
* **Real code, real tools, real tests.** The agent operates on a genuine,
  vendored open-source repository (``toml``) through real ``grep`` / ``read`` /
  ``edit`` / ``run_tests`` tools that mutate an on-disk working copy. Success is
  decided by actually running ``pytest``, never by a bespoke checker that only
  the authors can see.
* **Honest cost.** The token axis is the *real* prompt+completion token count
  reported by the provider's usage API, so "reading the whole repository"
  genuinely costs what it costs. Latency is wall-clock.
* **A legitimate baseline.** The over-reading baseline is a real agent told to
  "be thorough", not a straw man that mechanically walks the tree. The head-line
  comparison is E3 vs. a plain ReAct agent *and* vs. that thorough agent.
* **A measured oracle.** ``C_min`` is obtained by running a minimal scripted
  trajectory through the *same* instrumented tools, not asserted by hand.

See :mod:`llm_case.runner` for the entry point and ``README.md`` for how each
of the four critiques is addressed.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "__version__",
]
