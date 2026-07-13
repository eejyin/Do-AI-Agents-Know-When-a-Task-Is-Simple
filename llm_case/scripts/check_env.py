"""Environment doctor: what's installed, what keys are set, what tasks exist.

Run this first: ``python scripts/check_env.py``
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _have(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


def main() -> None:
    print("Python:", sys.version.split()[0])
    print("\nPackages:")
    for m in ["anthropic", "openai", "pytest", "pandas", "numpy"]:
        print(f"  {m:10s}: {'installed' if _have(m) else 'MISSING (pip install ' + m + ')'}")

    print("\nCredentials / endpoints:")
    print("  ANTHROPIC_API_KEY:", "set" if os.environ.get("ANTHROPIC_API_KEY") else "not set")
    print("  OPENAI_API_KEY   :", "set" if os.environ.get("OPENAI_API_KEY") else "not set")
    print("  LLM_BASE_URL     :", os.environ.get("LLM_BASE_URL", "(none)"))

    from llm_case.tasks import REPO_DIR, get_tasks
    print("\nTask repo template:", REPO_DIR)
    print("  exists:", REPO_DIR.exists())
    tasks = get_tasks()
    print(f"\nTasks ({len(tasks)}):")
    for t in tasks:
        print(f"  {t.task_id:26s} L{t.level}  gold_files={len(t.oracle_files)}  [{', '.join(t.tags)}]")

    print("\nNext steps:")
    print("  1) Validate the pipeline WITHOUT any API key:")
    print("       python scripts/smoke_test.py")
    print("  2) Run the real study (needs a key):")
    print("       $env:ANTHROPIC_API_KEY='...'; python scripts/run_llm_case.py "
          "--backend anthropic --model claude-3-5-sonnet-latest")


if __name__ == "__main__":
    main()
