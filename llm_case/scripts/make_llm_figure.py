"""Two-panel grouped bar chart of LLM-Case real tokens and wall-clock latency by policy and task tier.

Reads a run CSV (default: the repeats run if present, else the single run) and
writes ``Fig7.pdf`` into the manuscript's ``figs/`` folder (detected by looking
for the sibling directory that contains ``main.tex``), plus a PNG preview into
``results/``. Error bars are the per-cell standard deviation across repeats;
a policy/tier cell that does not reach 100% success is marked with ``x``.

    python scripts/make_llm_figure.py [path/to/llm_runs.csv]
"""
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent  # LLM_case

POLICIES = ["MCF_Thorough", "ReAct", "E3"]
LABELS = {"MCF_Thorough": "MCF-thorough", "ReAct": "ReAct", "E3": "E3 (ours)"}
COLORS = {"MCF_Thorough": "#d1495b", "ReAct": "#edae49", "E3": "#2e86ab"}


def find_csv() -> Path:
    for p in (ROOT / "results" / "openai_r3" / "llm_runs.csv",
              ROOT / "results" / "openai" / "llm_runs.csv"):
        if p.exists():
            return p
    raise SystemExit("no llm_runs.csv found under results/")


def find_figs_dir() -> Path:
    jetai = ROOT.parent.parent  # LLM_case -> code -> JETAI
    if jetai.is_dir():
        for d in jetai.iterdir():
            if d.is_dir() and (d / "main.tex").exists() and (d / "figs").is_dir():
                return d / "figs"
    return ROOT / "results"


def _draw(ax, data, suc, levels, ylabel, title):
    x = np.arange(len(levels))
    w = 0.26
    for i, pol in enumerate(POLICIES):
        means = [float(np.mean(data[(l, pol)])) if data[(l, pol)] else 0.0 for l in levels]
        stds = [float(np.std(data[(l, pol)])) if len(data[(l, pol)]) > 1 else 0.0 for l in levels]
        ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3,
               label=LABELS[pol], color=COLORS[pol], edgecolor="black", linewidth=0.4)
        for j, l in enumerate(levels):
            sr = float(np.mean(suc[(l, pol)])) if suc[(l, pol)] else 1.0
            if sr < 1.0:
                ax.text(x[j] + (i - 1) * w, means[j] * 1.05, "x", ha="center",
                        va="bottom", color="black", fontsize=11, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["Level 1\n(local)", "Level 2\n(cross-file)", "Level 3\n(repo, deceptive)"])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8.5)
    ax.margins(y=0.15)


def main() -> None:
    csvp = Path(sys.argv[1]) if len(sys.argv) > 1 else find_csv()
    rows = list(csv.DictReader(open(csvp, newline="", encoding="utf-8")))
    tok = collections.defaultdict(list)   # (level, policy) -> [tokens]
    lat = collections.defaultdict(list)   # (level, policy) -> [latency, s]
    suc = collections.defaultdict(list)   # (level, policy) -> [success]
    for r in rows:
        key = (int(r["level"]), r["policy"])
        tok[key].append(float(r["tokens"]))
        lat[key].append(float(r["latency"]))
        suc[key].append(int(r["success"]))

    levels = [1, 2, 3]
    runs = max(collections.Counter((r["task_id"], r["policy"]) for r in rows).values(), default=1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
    _draw(ax1, tok, suc, levels, "Mean real tokens (log scale)",
          "(a) Real tokens by policy and tier")
    _draw(ax2, lat, suc, levels, "Mean wall-clock latency, s (log scale)",
          "(b) Wall-clock latency by policy and tier")
    ax1.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    fig.suptitle(f"LLM-Case on gpt-4o "
                 f"({runs} run{'s' if runs > 1 else ''}/task; x = tier not 100% solved)",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    figs = find_figs_dir()
    figs.mkdir(parents=True, exist_ok=True)
    out_pdf = figs / "Fig7.pdf"
    fig.savefig(out_pdf)
    (ROOT / "results").mkdir(exist_ok=True)
    fig.savefig(ROOT / "results" / "llm_tokens.png", dpi=140)
    print(f"source={csvp} runs/task={runs}")
    print(f"wrote {out_pdf}")
    print(f"wrote {ROOT / 'results' / 'llm_tokens.png'}")


if __name__ == "__main__":
    main()
