"""A real, on-disk agent workspace.

Unlike :mod:`e3.environment` (an in-memory table of costs), this workspace is a
genuine copy of a repository on disk.  The tools mutate real files and
``run_tests`` really shells out to ``pytest``.  The class also tracks, for the
cost model, which files have been *observed* (seen in a grep hit or a read) and
which have been *inspected* (fully read into context), and it measures the
wall-clock latency of every operation.

Token cost is intentionally **not** charged here: the true token cost of pulling
a file into context is already paid on the next model turn (the file content
becomes a tool-result message that the provider counts in ``input_tokens``).
Charging it again locally would double-count, so the ledger's token axis is fed
only by real provider usage (see :mod:`llm_case.agent`).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

_TEXT_SUFFIXES = {
    ".py", ".pyi", ".txt", ".md", ".rst", ".cfg", ".ini", ".toml", ".json",
    ".html", ".css", ".js", ".ts", ".yaml", ".yml", ".svg", ".c", ".h",
}


@dataclass
class ToolOutcome:
    """Result of one tool call: what the model sees + real latency."""

    observation: str
    latency: float
    inspected_new_file: bool = False
    ok: bool = True


class Workspace:
    """A disposable working copy of a task repository."""

    def __init__(self, template_dir: str | Path, keep: bool = False):
        self.template_dir = Path(template_dir)
        if not self.template_dir.is_dir():
            raise FileNotFoundError(f"template repo not found: {self.template_dir}")
        self._keep = keep
        self.root = Path(tempfile.mkdtemp(prefix="llmcase_ws_"))
        # Copy the template into <tmp>/repo so paths shown to the model are clean.
        self.repo = self.root / "repo"
        shutil.copytree(self.template_dir, self.repo)
        self.observed_files: Set[str] = set()
        self.inspected_files: Set[str] = set()

    # -- path helpers ------------------------------------------------------
    def _resolve(self, rel: str) -> Path:
        rel = rel.strip().lstrip("/").replace("\\", "/")
        p = (self.repo / rel).resolve()
        # Guard against path traversal outside the working copy.
        if not str(p).startswith(str(self.repo.resolve())):
            raise ValueError(f"path escapes workspace: {rel}")
        return p

    def _rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.repo.resolve()).as_posix()

    def _iter_files(self) -> List[Path]:
        return [p for p in self.repo.rglob("*") if p.is_file()]

    # -- tools -------------------------------------------------------------
    def list_dir(self, path: str = ".") -> ToolOutcome:
        t0 = time.perf_counter()
        base = self._resolve(path)
        if not base.exists():
            return ToolOutcome(f"error: no such directory '{path}'",
                               time.perf_counter() - t0, ok=False)
        if base.is_file():
            return ToolOutcome(f"'{path}' is a file, not a directory",
                               time.perf_counter() - t0, ok=False)
        children = []
        for c in sorted(base.iterdir()):
            children.append(c.name + ("/" if c.is_dir() else ""))
        obs = f"{path}:\n" + "\n".join(children) if children else f"{path}: (empty)"
        return ToolOutcome(obs, time.perf_counter() - t0)

    def grep(self, pattern: str) -> ToolOutcome:
        t0 = time.perf_counter()
        if not pattern:
            return ToolOutcome("error: empty pattern", time.perf_counter() - t0, ok=False)
        hits: Dict[str, int] = {}
        for p in self._iter_files():
            if p.suffix.lower() not in _TEXT_SUFFIXES:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            c = text.count(pattern)
            if c:
                rel = self._rel(p)
                hits[rel] = c
                self.observed_files.add(rel)
        if not hits:
            obs = f"no matches for '{pattern}'"
        else:
            lines = [f"{rel}: {c} match(es)" for rel, c in sorted(hits.items())]
            obs = f"matches for '{pattern}':\n" + "\n".join(lines)
        return ToolOutcome(obs, time.perf_counter() - t0)

    def read_file(self, path: str) -> ToolOutcome:
        t0 = time.perf_counter()
        p = self._resolve(path)
        if not p.exists() or not p.is_file():
            return ToolOutcome(f"error: no such file '{path}'",
                               time.perf_counter() - t0, ok=False)
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:  # pragma: no cover
            return ToolOutcome(f"error reading '{path}': {e}",
                               time.perf_counter() - t0, ok=False)
        rel = self._rel(p)
        self.observed_files.add(rel)
        new = rel not in self.inspected_files
        self.inspected_files.add(rel)
        numbered = "\n".join(f"{i+1:4d}| {ln}" for i, ln in enumerate(text.splitlines()))
        return ToolOutcome(f"{rel}:\n{numbered}", time.perf_counter() - t0,
                           inspected_new_file=new)

    def edit_file(self, path: str, old_str: str, new_str: str) -> ToolOutcome:
        t0 = time.perf_counter()
        p = self._resolve(path)
        if not p.exists() or not p.is_file():
            return ToolOutcome(f"error: no such file '{path}'",
                               time.perf_counter() - t0, ok=False)
        text = p.read_text(encoding="utf-8", errors="replace")
        n = text.count(old_str)
        if n == 0:
            return ToolOutcome(
                f"error: old_str not found in '{path}'. Read the file to copy an "
                "exact substring.", time.perf_counter() - t0, ok=False)
        if n > 1:
            return ToolOutcome(
                f"error: old_str occurs {n} times in '{path}'; make it unique "
                "(add surrounding context).", time.perf_counter() - t0, ok=False)
        p.write_text(text.replace(old_str, new_str), encoding="utf-8")
        return ToolOutcome(f"edited '{path}' (1 replacement).",
                           time.perf_counter() - t0)

    def run_tests(self, paths: Optional[List[str]] = None,
                  quiet: bool = True) -> ToolOutcome:
        t0 = time.perf_counter()
        cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"]
        cmd.append("-q" if quiet else "-v")
        if paths:
            cmd.extend(paths)
        try:
            proc = subprocess.run(
                cmd, cwd=str(self.repo), capture_output=True, text=True,
                timeout=180,
            )
        except subprocess.TimeoutExpired:
            return ToolOutcome("tests timed out after 180s", time.perf_counter() - t0,
                               ok=False)
        out = (proc.stdout or "") + (proc.stderr or "")
        passed = proc.returncode == 0
        tail = "\n".join(out.strip().splitlines()[-25:])
        status = "PASSED" if passed else "FAILED"
        return ToolOutcome(f"tests {status}\n{tail}", time.perf_counter() - t0,
                           ok=passed)

    # -- lifecycle ---------------------------------------------------------
    def copy_current_state(self, dest: str | Path) -> Path:
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(self.repo, dest)
        return dest

    def cleanup(self) -> None:
        if self._keep:
            return
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(self, *exc) -> None:
        self.cleanup()
