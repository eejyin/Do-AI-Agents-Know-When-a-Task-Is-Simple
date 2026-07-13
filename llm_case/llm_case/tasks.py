"""MSE-Bench-LLM tasks defined over a *real* vendored library (``toml``).

Each task is a concrete edit to genuine open-source code whose success is
decided by **actually running the change through Python** (a hidden ``pytest``
acceptance module), never by a bespoke in-memory checker.  The tasks span the
same three complexity tiers as the simulated benchmark, but here the tiers are a
property of the real import graph of ``toml``:

* **Level 1** -- a single-file local edit (bump ``__version__`` / ``_spec_`` in
  ``toml/__init__.py``). The rest of the repository is irrelevant, so reading it
  is pure redundancy.
* **Level 2** -- rename a public class defined in one module and re-exported by
  ``toml/__init__.py`` (``TomlPreserveCommentDecoder``, ``TomlArraySeparatorEncoder``).
  Two files must change.
* **Level 3** -- rename the base class ``TomlDecoder``. The instruction sounds
  local ("the decoder base class") but a correct change must also update the
  ``__init__`` re-export *and* ``toml/ordered.py``, which imports and subclasses
  it. This is the deceptive, repository-level tier that punishes under-scoping
  and exercises E3's *Expand* stage -- and it is real coupling, not a synthetic
  alias.

Every task also carries the *minimum-sufficient* edit (the gold patch) so that
``C_min`` can be **measured** by running that minimal trajectory through the same
instrumented tools, rather than asserted.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from .accounting import CostModel, CostVector, Ledger
from .workspace import Workspace

_HERE = Path(__file__).resolve().parent
REPO_DIR = _HERE.parent / "tasks" / "repo_toml"
ACCEPT_DIR = _HERE.parent / "tasks" / "acceptance"


def estimate_tokens(text: str) -> int:
    """~4 characters per token, matching :mod:`e3.environment`."""
    return max(1, math.ceil(len(text) / 4))


@dataclass
class OracleResult:
    task_id: str
    level: int
    success: bool
    latency: float
    tokens: int
    tool_calls: int
    files: int
    scalar_cost: float


@dataclass
class LLMTask:
    task_id: str
    level: int
    instruction: str
    symbol: str                       # salient token (used by the oracle probe)
    oracle_edits: List[Tuple[str, str, str]]   # (relpath, old, new) applied to ALL occurrences
    oracle_files: List[str]           # distinct files the minimal patch touches
    acceptance: str                   # filename in ACCEPT_DIR (hidden grader)
    tags: List[str] = field(default_factory=list)
    template_dir: Path = REPO_DIR

    # -- authoritative grading -------------------------------------------
    def grade(self, repo: Path) -> Tuple[bool, str]:
        """Run the hidden acceptance test against a repository state.

        The acceptance module is copied into an isolated duplicate of ``repo``
        and executed with ``pytest`` in a fresh subprocess (no import caching),
        so the verdict reflects real behaviour of the produced code.
        """
        acc = ACCEPT_DIR / self.acceptance
        if not acc.is_file():
            raise FileNotFoundError(f"missing acceptance test: {acc}")
        tmp = Path(tempfile.mkdtemp(prefix="llmcase_grade_"))
        try:
            dst = tmp / "repo"
            shutil.copytree(repo, dst)
            (dst / "tests").mkdir(exist_ok=True)
            shutil.copy(acc, dst / "tests" / "_acceptance_grader.py")
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                 str(dst / "tests" / "_acceptance_grader.py")],
                cwd=str(dst), capture_output=True, text=True, timeout=180,
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            return proc.returncode == 0, out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # -- measured minimum-sufficient (oracle) trajectory -----------------
    def oracle(self, model: CostModel | None = None) -> OracleResult:
        """Measure ``C_min`` by running the gold patch through the real tools.

        The minimal knowledgeable path: one ``grep`` for the salient symbol,
        read exactly the files the patch touches, apply the edits, run the tests.
        The token axis is charged the *minimum context a solver must load* --
        the real byte size of exactly those gold files -- so the oracle is a
        genuine floor rather than a zero-token fiction.
        """
        model = model or CostModel()
        ws = Workspace(self.template_dir)
        ledger = Ledger()
        try:
            g = ws.grep(self.symbol)
            ledger.record("grep", CostVector(latency=g.latency, tool_calls=1))
            ctx_chars = 0
            for rel in self.oracle_files:
                r = ws.read_file(rel)
                ledger.record("read_file", CostVector(
                    latency=r.latency, tool_calls=1,
                    files=1 if r.inspected_new_file else 0))
                ctx_chars += len((ws.repo / rel).read_text(encoding="utf-8", errors="replace"))
            # one search-and-replace edit per file (an expert's minimal action)
            for rel, old, new in self.oracle_edits:
                p = ws.repo / rel
                text = p.read_text(encoding="utf-8", errors="replace")
                if old not in text:
                    raise AssertionError(f"oracle edit not applicable: {rel} <- {old!r}")
                p.write_text(text.replace(old, new), encoding="utf-8")
                ledger.record("edit_file", CostVector(latency=0.05, tool_calls=1))
            # the unavoidable context of a single minimal pass
            min_tokens = estimate_tokens(self.instruction) + estimate_tokens("x" * ctx_chars)
            ledger.record("llm", CostVector(latency=0.0, tokens=min_tokens,
                                            in_tokens=min_tokens, out_tokens=0))
            t = ws.run_tests()
            ledger.record("run_tests", CostVector(latency=t.latency, tool_calls=1))
            ok, _ = self.grade(ws.repo)
            total = ledger.total()
            return OracleResult(
                task_id=self.task_id, level=self.level, success=ok,
                latency=total.latency, tokens=total.tokens,
                tool_calls=total.tool_calls, files=total.files,
                scalar_cost=model.scalar(total),
            )
        finally:
            ws.cleanup()


# ---------------------------------------------------------------------------
# The concrete task suite over vendored ``toml`` 0.10.2
# ---------------------------------------------------------------------------
def build_tasks() -> List[LLMTask]:
    return [
        LLMTask(
            task_id="toml_L1_version",
            level=1,
            instruction=(
                "Bump the package version in toml/__init__.py: set __version__ "
                "to \"0.10.3\" (it is currently \"0.10.2\"). Change nothing else."
            ),
            symbol="__version__",
            oracle_edits=[("toml/__init__.py", '__version__ = "0.10.2"',
                           '__version__ = "0.10.3"')],
            oracle_files=["toml/__init__.py"],
            acceptance="toml_L1_version.py",
            tags=["level1", "local", "version"],
        ),
        LLMTask(
            task_id="toml_L1_spec",
            level=1,
            instruction=(
                "Update the supported TOML spec version in toml/__init__.py: set "
                "_spec_ to \"1.0.0\" (it is currently \"0.5.0\"). Change nothing else."
            ),
            symbol="_spec_",
            oracle_edits=[("toml/__init__.py", '_spec_ = "0.5.0"',
                           '_spec_ = "1.0.0"')],
            oracle_files=["toml/__init__.py"],
            acceptance="toml_L1_spec.py",
            tags=["level1", "local", "version"],
        ),
        LLMTask(
            task_id="toml_L2_commentdecoder",
            level=2,
            instruction=(
                "Rename the public class TomlPreserveCommentDecoder to "
                "TomlCommentPreservingDecoder. After the change, "
                "`import toml; toml.TomlCommentPreservingDecoder` must work and the "
                "old name must no longer be importable from the toml package."
            ),
            symbol="TomlPreserveCommentDecoder",
            oracle_edits=[
                ("toml/decoder.py", "TomlPreserveCommentDecoder",
                 "TomlCommentPreservingDecoder"),
                ("toml/__init__.py", "TomlPreserveCommentDecoder",
                 "TomlCommentPreservingDecoder"),
            ],
            oracle_files=["toml/decoder.py", "toml/__init__.py"],
            acceptance="toml_L2_commentdecoder.py",
            tags=["level2", "cross-file", "rename"],
        ),
        LLMTask(
            task_id="toml_L2_arrayseparator",
            level=2,
            instruction=(
                "Rename the public class TomlArraySeparatorEncoder to "
                "TomlArraySepEncoder. After the change, the old name must no longer "
                "be importable from the toml package and the new name must work."
            ),
            symbol="TomlArraySeparatorEncoder",
            oracle_edits=[
                ("toml/encoder.py", "TomlArraySeparatorEncoder", "TomlArraySepEncoder"),
                ("toml/__init__.py", "TomlArraySeparatorEncoder", "TomlArraySepEncoder"),
            ],
            oracle_files=["toml/encoder.py", "toml/__init__.py"],
            acceptance="toml_L2_arrayseparator.py",
            tags=["level2", "cross-file", "rename"],
        ),
        LLMTask(
            task_id="toml_L3_decoderbase",
            level=3,
            instruction=(
                "Rename the decoder base class TomlDecoder to TomlDecoderBase. "
                "Keep the library fully working: after the change the package must "
                "still import, toml.loads must still work, and the old name must no "
                "longer be importable from the toml package."
            ),
            symbol="TomlDecoder",
            oracle_edits=[
                ("toml/decoder.py", "TomlDecoder", "TomlDecoderBase"),
                ("toml/__init__.py", "TomlDecoder", "TomlDecoderBase"),
                ("toml/ordered.py", "TomlDecoder", "TomlDecoderBase"),
            ],
            oracle_files=["toml/decoder.py", "toml/__init__.py", "toml/ordered.py"],
            acceptance="toml_L3_decoderbase.py",
            tags=["level3", "repo-level", "deceptive", "rename"],
        ),
    ]


def get_tasks(ids: List[str] | None = None) -> List[LLMTask]:
    tasks = build_tasks()
    if ids:
        keep = set(ids)
        tasks = [t for t in tasks if t.task_id in keep]
    return tasks
