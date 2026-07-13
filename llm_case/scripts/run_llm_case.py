"""Run the real-LLM E3 case study.

Examples (PowerShell):

    # Anthropic (native tool use)
    $env:ANTHROPIC_API_KEY = "sk-ant-..."
    python scripts/run_llm_case.py --backend anthropic --model claude-3-5-sonnet-latest

    # OpenAI
    $env:OPENAI_API_KEY = "sk-..."
    python scripts/run_llm_case.py --backend openai --model gpt-4o

    # Any OpenAI-compatible endpoint (e.g. a proxied Claude)
    $env:LLM_API_KEY = "..."; $env:LLM_BASE_URL = "https://.../v1"
    python scripts/run_llm_case.py --backend compat --model <model-id>

Only the selected policies/tasks are run; results land in ``results/``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_case.prompts import POLICIES               # noqa: E402
from llm_case.runner import DEFAULT_OUT, SuiteConfig, run_suite   # noqa: E402
from llm_case.tasks import get_tasks                 # noqa: E402

_DEFAULT_MODEL = {
    "anthropic": "claude-3-5-sonnet-latest",
    "openai": "gpt-4o",
    "openai_text": "gpt-4o",
    "compat": "gpt-4o",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="anthropic",
                    choices=["anthropic", "openai", "openai_text", "compat"])
    ap.add_argument("--model", default=None, help="provider model id")
    ap.add_argument("--policies", nargs="+", default=list(POLICIES),
                    help=f"subset of {list(POLICIES)}")
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="subset of task ids (default: all)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--base-url", default=None, help="override for --backend compat")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--list", action="store_true", help="list tasks and exit")
    args = ap.parse_args()

    if args.list:
        for t in get_tasks():
            print(f"{t.task_id:26s} L{t.level}  [{', '.join(t.tags)}]")
        return

    cfg = SuiteConfig(
        backend=args.backend,
        model=args.model or _DEFAULT_MODEL[args.backend],
        policies=args.policies,
        task_ids=args.tasks,
        repeats=args.repeats,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        base_url=args.base_url,
        out_dir=Path(args.out),
    )
    print(f"backend={cfg.backend} model={cfg.model} policies={cfg.policies} "
          f"repeats={cfg.repeats} -> {cfg.out_dir}\n")
    run_suite(cfg)


if __name__ == "__main__":
    main()
