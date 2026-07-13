"""Regenerate every paper figure from the result tables into ``figs/``.

The figures are designed to *show the argument*, not merely decorate it:

* ``Fig1.pdf``  -- the E3 control loop (Estimate -> Execute -> Expand) drawn as
  an initial-operating-point pipeline with a progressive-expansion feedback arc;
* ``Fig2.pdf``  -- mean ACRR by task level, foregrounding the paper's signature
  result: *redundancy is largest on the simplest tasks*;
* ``Fig3.pdf``  -- a three-panel efficiency dashboard: success-vs-cost Pareto
  (with per-task spread), where the cost goes, and E3's per-axis reductions;
* ``Fig5.pdf``  -- the anatomy of redundancy: the motivating case unrolled as a
  running-cost trajectory, beside the estimator's calibration matrix that makes
  optimistic estimation safe;
* ``grabs.pdf`` -- a self-contained graphical abstract.

``Fig4.pdf`` (the power-flow case study) is produced by
``scripts/power_flow_analogy.py``.

Run ``scripts/run_experiments.py`` first so the CSVs exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e3 import (  # noqa: E402
    CostModel,
    E3Agent,
    FixedReActAgent,
    MaxContextFirstAgent,
    AdaptiveRetrievalAgent,
    OracleAgent,
    build_benchmark,
    estimator_accuracy,
    estimator_confusion,
    gmail_icon_task,
    run_policies,
    traced_run,
    weight_sensitivity,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _figs_dir() -> Path:
    r"""Directory the figures are written to.

    Prefer the LaTeX manuscript's own ``figs/`` folder -- the one ``main.tex``
    actually ``\includegraphics``-es -- so regenerating never drifts from what
    the paper compiles.  Fall back to the code repository's ``../figs`` when no
    manuscript is present (i.e. the code released standalone).
    """
    for sub in sorted(ROOT.iterdir()):
        if sub.is_dir() and (sub / "main.tex").exists():
            return sub / "figs"
    return ROOT / "figs"


FIGS = _figs_dir()

# ---------------------------------------------------------------------------
# A single, consistent visual language for the whole paper.
# ---------------------------------------------------------------------------
INK = "#1c1c1c"
MUTED = "#6f6f6f"
GRIDC = "#d7d7d7"

COLORS = {
    "MaxContextFirst": "#b2182b",   # over-thinking baseline: deep red
    "FixedReAct": "#e08214",        # under-powered baseline: amber
    "AdaptiveRetrieval": "#35978f", # strong adaptive baseline: teal
    "E3": "#2166ac",                # ours: strong blue
    "Oracle": "#1a1a1a",            # minimum-sufficient reference: near-black
}
PRETTY = {
    "MaxContextFirst": "Max-Context-First",
    "FixedReAct": "Fixed ReAct",
    "AdaptiveRetrieval": "Adaptive Retrieval",
    "E3": "E3 (ours)",
    "Oracle": "Oracle",
}
POLICIES = ["MaxContextFirst", "FixedReAct", "E3"]
# Full comparison set including the strong adaptive baseline, in cost order.
POLICIES4 = ["MaxContextFirst", "AdaptiveRetrieval", "FixedReAct", "E3"]
STAGE = {"estimate": "#2166ac", "execute": "#1a9850", "expand": "#b2182b"}


def _rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#4d4d4d",
        "axes.linewidth": 0.9,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.default": "regular",
    })


def _despine(ax, left=True, bottom=True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)


def _load() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "runs_default.csv")


# ===========================================================================
# Figure 1 -- the E3 control loop
# ===========================================================================
def fig1_schematic() -> None:
    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def card(x, y, w, h, color, title, subtitle):
        ax.add_patch(FancyBboxPatch(
            (x + 0.04, y - 0.06), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            linewidth=0, facecolor="#0000000f", zorder=1))       # soft shadow
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.14",
            linewidth=1.8, edgecolor=color, facecolor=color + "12", zorder=2))
        ax.add_patch(FancyBboxPatch(
            (x, y + h - 0.52), w, 0.52,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            linewidth=0, facecolor=color, zorder=3))
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="center",
                color="white", fontsize=11.5, fontweight="bold", zorder=4)
        ax.text(x + w / 2, y + h - 0.75, subtitle, ha="center", va="center",
                color=MUTED, fontsize=8.0, style="italic", zorder=4)

    # -- Input task ---------------------------------------------------------
    ax.text(0.12, 4.0, r"Task $\tau=(q,\,E,\,V)$", ha="left", va="center",
            fontsize=10.5, fontweight="bold", color=INK)
    ax.text(0.12, 3.66, "query · environment · acceptance check", ha="left",
            va="center", fontsize=8.0, color=MUTED, style="italic")

    y0, h = 0.7, 2.5
    card(0.25, y0, 3.0, h, STAGE["estimate"], "1 · Estimate", "initial operating point")
    card(3.75, y0, 2.9, h, STAGE["execute"], "2 · Execute", "minimum viable path")
    card(7.15, y0, 2.6, h, STAGE["expand"], "3 · Expand", "only when evidence demands")

    # -- Estimate: the x0 gauge chip ---------------------------------------
    gx, gy, gw = 0.5, 0.98, 2.4
    ax.text(gx + gw / 2 - 0.05, y0 + h - 0.98,
            r"$x_0=(\hat d,\ \hat s,\ \hat r,\ \hat c)$",
            ha="center", va="center", fontsize=9.5, color=INK)
    gauges = [(r"difficulty $\hat d$", 0.30), (r"scope $\hat s$", 0.22),
              (r"risk $\hat r$", 0.20), (r"confidence $\hat c$", 0.85)]
    for i, (lab, frac) in enumerate(gauges):
        yy = gy + 0.78 - i * 0.235
        ax.add_patch(Rectangle((gx + 1.02, yy), 1.2, 0.12, facecolor="#e8e8e8",
                               edgecolor="none", zorder=4))
        ax.add_patch(Rectangle((gx + 1.02, yy), 1.2 * frac, 0.12,
                               facecolor=STAGE["estimate"], edgecolor="none", zorder=5))
        ax.text(gx + 0.96, yy + 0.06, lab, ha="right", va="center",
                fontsize=7.0, color=INK, zorder=5)

    # -- Execute: the minimal action chain ---------------------------------
    chain = ["locate", "edit", "verify"]
    cx, cy = 3.98, 1.42
    for i, step in enumerate(chain):
        bx = cx + i * 0.86
        ax.add_patch(FancyBboxPatch((bx, cy), 0.72, 0.42,
                     boxstyle="round,pad=0.02,rounding_size=0.08",
                     linewidth=1.1, edgecolor=STAGE["execute"],
                     facecolor="white", zorder=5))
        ax.text(bx + 0.36, cy + 0.21, step, ha="center", va="center",
                fontsize=7.6, color=STAGE["execute"], zorder=6)
        if i < len(chain) - 1:
            ax.add_patch(FancyArrowPatch((bx + 0.72, cy + 0.21),
                         (bx + 0.86, cy + 0.21), arrowstyle="-|>",
                         mutation_scale=9, linewidth=1.0,
                         color=STAGE["execute"], zorder=6))
    ax.text(cx + 1.28, cy - 0.34, "scope sized to $\\hat d$;\neffort scaled to $\\hat r$",
            ha="center", va="center", fontsize=7.3, color=MUTED, style="italic")

    # -- Expand: widen scope (stacked cards) -------------------------------
    ex, ey = 7.45, 1.2
    for i in range(3):
        ax.add_patch(Rectangle((ex + i * 0.11, ey + i * 0.11), 1.6, 0.46,
                     facecolor="white", edgecolor=STAGE["expand"],
                     linewidth=1.0, alpha=0.55 + 0.15 * i, zorder=4 + i))
    ax.text(ex + 0.9, ey + 0.62, r"scope $\ell \to \ell{+}1$",
            ha="center", va="center", fontsize=7.8, color=STAGE["expand"], zorder=8)
    ax.text(ex + 0.9, ey - 0.2, "reuse cached hits;\nfollow imports (L3)",
            ha="center", va="center", fontsize=7.1, color=MUTED, zorder=8)

    # -- Forward arrows -----------------------------------------------------
    for x0a, x1a in [(3.25, 3.75), (6.65, 7.15)]:
        ax.add_patch(FancyArrowPatch((x0a, y0 + h / 2), (x1a, y0 + h / 2),
                     arrowstyle="-|>", mutation_scale=18, linewidth=1.9,
                     color="#555555", zorder=6))

    # -- Feedback arc: Expand -> Execute (replan) --------------------------
    ax.add_patch(FancyArrowPatch((8.4, y0 + 0.02), (5.2, y0 + 0.02),
                 arrowstyle="-|>", mutation_scale=15, linewidth=1.7,
                 color=STAGE["expand"], connectionstyle="arc3,rad=0.34", zorder=6))
    ax.text(6.8, y0 - 0.56, "verification failed  →  widen scope  (≤ K expansions)",
            ha="center", va="center", fontsize=8.2, color=STAGE["expand"],
            fontweight="bold")

    # -- Success exit -------------------------------------------------------
    ax.add_patch(FancyArrowPatch((5.2, y0 + h + 0.02), (5.2, y0 + h + 0.55),
                 arrowstyle="-|>", mutation_scale=15, linewidth=1.7,
                 color=STAGE["execute"], zorder=6))
    ax.text(5.2, y0 + h + 0.74, "verified success  →  stop", ha="center",
            va="center", fontsize=9, color=STAGE["execute"], fontweight="bold")

    fig.savefig(FIGS / "Fig1.pdf")
    plt.close(fig)


# ===========================================================================
# Figure 2 -- ACRR by level (the signature result)
# ===========================================================================
def fig2_acrr_by_level(df: pd.DataFrame) -> None:
    g = df.groupby(["policy", "level"]).agg(
        acrr=("acrr", "mean"), success=("success", "mean")).reset_index()
    levels = [1, 2, 3]
    x = np.arange(len(levels))
    pols = POLICIES4
    width = 0.20

    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    _despine(ax)
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="both", linestyle=":", linewidth=0.6, color=GRIDC)

    UNSOLVED_H = 0.09   # visible hatched stub for a tier a policy cannot solve
    mcf_vals = []
    n = len(pols)
    for i, pol in enumerate(pols):
        heights, labels, solved = [], [], []
        for lv in levels:
            row = g[(g.policy == pol) & (g.level == lv)]
            a = float(row.acrr.iloc[0]) if len(row) else np.nan
            s = float(row.success.iloc[0]) if len(row) else 0.0
            ok = s >= 0.999
            solved.append(ok)
            heights.append(max(a, 1e-3) if ok else UNSOLVED_H)
            labels.append(f"{a:.2f}" if ok else "unsolved")
        if pol == "MaxContextFirst":
            mcf_vals = heights
        off = (i - (n - 1) / 2.0) * width
        bars = ax.bar(x + off, heights, width, label=PRETTY[pol],
                      color=COLORS[pol], edgecolor="white", linewidth=0.8, zorder=3)
        for b, lab, ok in zip(bars, labels, solved):
            if not ok:
                b.set_hatch("////")
                b.set_facecolor("white")
                b.set_edgecolor(COLORS[pol])
                b.set_linewidth(1.1)
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.08,
                    lab, ha="center", va="bottom",
                    fontsize=6.2 if not ok else 6.8,
                    color=COLORS[pol], fontweight="bold",
                    rotation=90)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Level {lv}\n{n2}" for lv, n2 in
                        zip(levels, ["single-file", "cross-file", "repo-level"])])
    ax.set_ylabel("Mean ACRR   (log scale)")
    ax.set_ylim(0.03, 95)

    # Oracle reference line (100% redundancy marker).
    ax.axhline(1.0, color=MUTED, linestyle="--", linewidth=0.8, zorder=1)
    ax.text(2.44, 1.08, "100% redundancy", ha="right", va="bottom",
            fontsize=7.2, color=MUTED)

    # The message: MCF redundancy RISES as tasks get simpler.
    xm = x + (0 - (n - 1) / 2.0) * width
    ax.plot(xm, mcf_vals, color=COLORS["MaxContextFirst"], linewidth=1.3,
            linestyle=(0, (4, 2)), alpha=0.7, zorder=2)
    ax.annotate("redundancy grows\nas tasks get simpler",
                xy=(xm[0], mcf_vals[0] * 1.1), xytext=(0.7, 58),
                fontsize=8.6, color=COLORS["MaxContextFirst"], fontweight="bold",
                ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=COLORS["MaxContextFirst"],
                                lw=1.4, connectionstyle="arc3,rad=-0.25"))

    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13),
              columnspacing=1.0, handletextpad=0.5)
    ax.text(0.0, 0.028, "hatched = tier not solved",
            transform=ax.get_xaxis_transform(),
            fontsize=7.4, color=MUTED, ha="left")
    fig.savefig(FIGS / "Fig2.pdf")
    plt.close(fig)


# ===========================================================================
# Figure 3 -- efficiency dashboard
# ===========================================================================
def fig3_dashboard(df: pd.DataFrame) -> None:
    m = CostModel()
    overall = df.groupby("policy").agg(
        cost=("scalar_cost", "mean"), success=("success", "mean"),
        latency=("latency", "mean"), tokens=("tokens", "mean"),
        tool_calls=("tool_calls", "mean"), files=("files", "mean")).reset_index()
    cmin = df["c_min"].mean()

    fig = plt.figure(figsize=(12.4, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.36)
    axL = fig.add_subplot(gs[0])
    axM = fig.add_subplot(gs[1])
    axR = fig.add_subplot(gs[2])

    # -- (a) Success vs cost Pareto with per-task spread -------------------
    _despine(axL)
    axL.grid(True, linestyle=":", linewidth=0.6, color=GRIDC)
    axL.set_axisbelow(True)
    rng = np.random.default_rng(7)
    for pol in POLICIES4:
        sub = df[df.policy == pol]
        jitter = 100 * sub.success + rng.normal(0, 1.1, len(sub))
        axL.scatter(sub.scalar_cost, jitter, s=9, color=COLORS[pol],
                    alpha=0.16, edgecolor="none", zorder=2)
    axL.axhspan(98, 106, xmin=0, xmax=0.22, color="#1a9850", alpha=0.06, zorder=1)
    for pol in POLICIES4:
        r = overall[overall.policy == pol].iloc[0]
        axL.scatter(r.cost, 100 * r.success, s=150, color=COLORS[pol],
                    edgecolor="white", linewidth=1.5, zorder=5, label=PRETTY[pol])
    axL.scatter(cmin, 100, marker="*", s=290, color=COLORS["Oracle"],
                edgecolor="white", linewidth=1.0, zorder=6)
    off = {"MaxContextFirst": (-8, -16, "right"), "FixedReAct": (-4, -15, "right"),
           "AdaptiveRetrieval": (16, 7, "left"), "E3": (0, 16, "center")}
    for pol in POLICIES4:
        r = overall[overall.policy == pol].iloc[0]
        dx, dy, ha = off[pol]
        axL.annotate(PRETTY[pol], (r.cost, 100 * r.success),
                     textcoords="offset points", xytext=(dx, dy), ha=ha,
                     fontsize=8.4, fontweight="bold", color=COLORS[pol])
    axL.annotate(r"Oracle $C_{\min}$", (cmin, 100), textcoords="offset points",
                 xytext=(13, -11), fontsize=8.6, fontweight="bold", color=INK)
    axL.annotate("", xy=(overall[overall.policy == "E3"].cost.iloc[0], 100.5),
                 xytext=(overall[overall.policy == "MaxContextFirst"].cost.iloc[0], 100.5),
                 arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.3,
                                 connectionstyle="arc3,rad=0.18"))
    axL.text(72, 92.5, "−85% cost,\nsame success", fontsize=8.2, color=MUTED,
             ha="center", style="italic")
    axL.set_xlabel("Mean execution cost  $C$   (lower is better)")
    axL.set_ylabel("Success rate (%)")
    axL.set_title("(a) Success vs. cost")
    axL.set_ylim(60, 108)
    axL.set_xlim(-4, 140)

    # -- (b) Weighted cost breakdown (stacked) -----------------------------
    _despine(axM)
    axM.grid(axis="y", linestyle=":", linewidth=0.6, color=GRIDC)
    axM.set_axisbelow(True)
    comps = {
        r"latency  $\alpha T$": ("latency", m.alpha, "#5b5b5b"),
        r"tokens  $\beta N_{tok}$": ("tokens", m.beta, "#9970ab"),
        r"tool calls  $\gamma N_{tool}$": ("tool_calls", m.gamma, "#4393c3"),
        r"files  $\delta N_{file}$": ("files", m.delta, "#d6604d"),
    }
    bottom = np.zeros(len(POLICIES4))
    xpos = np.arange(len(POLICIES4))
    for label, (col, w, c) in comps.items():
        vals = np.array([float(overall[overall.policy == p][col].iloc[0]) * w
                         for p in POLICIES4])
        axM.bar(xpos, vals, bottom=bottom, label=label, color=c,
                edgecolor="white", linewidth=0.7, width=0.62, zorder=3)
        bottom += vals
    for xp, tot in zip(xpos, bottom):
        axM.text(xp, tot + 2.5, f"{tot:.0f}", ha="center", fontsize=8.4,
                 fontweight="bold", color=INK)
    axM.set_xticks(xpos)
    axM.set_xticklabels([PRETTY[p] for p in POLICIES4], rotation=15, fontsize=8.2)
    axM.set_ylabel("Weighted cost contribution")
    axM.set_title("(b) Where the cost goes")
    axM.set_ylim(0, bottom.max() * 1.22)
    axM.legend(frameon=False, fontsize=7.6, loc="upper right",
               handlelength=1.1, labelspacing=0.3)

    # -- (c) E3's per-axis reduction vs MCF --------------------------------
    _despine(axR, left=False)
    axR.grid(axis="x", linestyle=":", linewidth=0.6, color=GRIDC)
    axR.set_axisbelow(True)
    b = overall[overall.policy == "MaxContextFirst"].iloc[0]
    e = overall[overall.policy == "E3"].iloc[0]
    axes_lbl = ["inspected\nfiles", "tokens", "latency", "tool\ncalls", "scalar\ncost"]
    keys = ["files", "tokens", "latency", "tool_calls", "cost"]
    reds = [100 * (b[k] - e[k]) / b[k] for k in keys]
    order = np.argsort(reds)
    ypos = np.arange(len(reds))
    for yi, oi in zip(ypos, order):
        axR.barh(yi, reds[oi], color=plt.cm.Blues(0.4 + 0.5 * reds[oi] / 100),
                 edgecolor="white", height=0.66, zorder=3)
        axR.text(reds[oi] - 2, yi, f"−{reds[oi]:.0f}%", ha="right", va="center",
                 fontsize=8.8, color="white", fontweight="bold")
    axR.set_yticks(ypos)
    axR.set_yticklabels([axes_lbl[o] for o in order], fontsize=8.4)
    axR.set_xlim(0, 100)
    axR.set_xlabel("E3 reduction vs. Max-Context-First")
    axR.set_title("(c) What expansion\nsuppresses", fontsize=10.2)

    fig.savefig(FIGS / "Fig3.pdf")
    plt.close(fig)


# ===========================================================================
# Figure 5 -- anatomy of redundancy + estimator calibration
# ===========================================================================
def fig5_anatomy() -> None:
    model = CostModel()
    task = gmail_icon_task()
    policies = [
        MaxContextFirstAgent(model),
        AdaptiveRetrievalAgent(model),
        FixedReActAgent(model),
        E3Agent(model),
        OracleAgent(model),
    ]
    trajs = {p.name: traced_run(p, task) for p in policies}

    fig = plt.figure(figsize=(11.6, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.28)
    axL = fig.add_subplot(gs[0])
    axR = fig.add_subplot(gs[1])

    # -- (a) running-cost trajectory on the motivating case ----------------
    _despine(axL)
    axL.grid(True, linestyle=":", linewidth=0.6, color=GRIDC)
    axL.set_axisbelow(True)
    order = ["MaxContextFirst", "AdaptiveRetrieval", "FixedReAct", "E3", "Oracle"]
    for name in order:
        tr = trajs[name]
        steps = np.arange(len(tr.cum_cost))
        axL.step(steps, tr.cum_cost, where="post", color=COLORS[name],
                 linewidth=2.4 if name in ("E3", "MaxContextFirst") else 1.6,
                 label=f"{PRETTY[name]}  (C={tr.total_cost:.1f})",
                 zorder=5 if name == "E3" else 3)
        axL.scatter(steps[-1], tr.cum_cost[-1], s=26, color=COLORS[name],
                    edgecolor="white", linewidth=0.8, zorder=6)
    mcf = trajs["MaxContextFirst"]
    e3 = trajs["E3"]
    fidx = [i + 1 for i, a in enumerate(mcf.actions) if a == "inspect_file"]
    axL.annotate("inspects all 7 project files\n(pure redundancy)",
                 xy=(fidx[-1], mcf.cum_cost[fidx[-1]]),
                 xytext=(fidx[-1] + 1.0, mcf.cum_cost[-1] * 0.58),
                 fontsize=8.2, color=COLORS["MaxContextFirst"], ha="center",
                 arrowprops=dict(arrowstyle="-|>", color=COLORS["MaxContextFirst"],
                                 lw=1.3, connectionstyle="arc3,rad=0.2"))
    axL.annotate("E3: estimate → locate → edit → verify",
                 xy=(len(e3.cum_cost) - 1, e3.cum_cost[-1]),
                 xytext=(len(e3.cum_cost) - 0.5, e3.cum_cost[-1] + 20),
                 fontsize=8.2, color=COLORS["E3"], ha="left",
                 arrowprops=dict(arrowstyle="-|>", color=COLORS["E3"], lw=1.3))
    axL.set_xlabel("Action index along the trajectory")
    axL.set_ylabel("Cumulative execution cost  $C$")
    axL.set_title("(a) Anatomy of redundancy: the motivating case, step by step")
    axL.legend(frameon=False, loc="upper left", fontsize=8.4)
    axL.set_xlim(-0.4, len(mcf.cum_cost) + 3.0)
    axL.set_ylim(0, mcf.cum_cost[-1] * 1.14)

    # -- (b) estimator calibration matrix ----------------------------------
    tasks = build_benchmark()
    cm = estimator_confusion(tasks, model).values
    _despine(axR, left=False, bottom=False)
    axR.imshow(cm, cmap="Blues", aspect="auto", vmin=0, vmax=cm.max() * 1.05)
    for i in range(3):
        for j in range(3):
            v = int(cm[i, j])
            if v == 0:
                continue
            axR.text(j, i, str(v), ha="center", va="center", fontsize=12,
                     fontweight="bold",
                     color="white" if v > cm.max() * 0.5 else INK)
            if j < i:   # under-scoped: true level > estimate
                axR.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                              edgecolor=COLORS["MaxContextFirst"], linewidth=2.6,
                              zorder=5))
    axR.set_xticks([0, 1, 2]); axR.set_yticks([0, 1, 2])
    axR.set_xticklabels(["1", "2", "3"])
    axR.set_yticklabels(["1", "2", "3"])
    axR.set_xlabel(r"Estimated difficulty  $\hat d$")
    axR.set_ylabel("True complexity level")
    axR.set_title("(b) Estimator calibration")
    n_under = int(np.tril(cm, -1).sum())
    axR.annotate(f"{n_under} under-scoped tasks\ncaught by Expand",
                 xy=(0, 2), xytext=(0.75, 2.66),
                 fontsize=8.4, color=COLORS["MaxContextFirst"], ha="center",
                 fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color=COLORS["MaxContextFirst"],
                                 lw=1.3))
    axR.set_ylim(2.95, -0.55)

    fig.savefig(FIGS / "Fig5.pdf")
    plt.close(fig)


# ===========================================================================
# Figure 6 -- robustness: held-out wording + cost-weight sensitivity
# ===========================================================================
def fig6_robustness(df: pd.DataFrame) -> None:
    """Two rebuttal panels: (a) the estimator's lexical cues can be broken
    without hurting E3's success; (b) the cost ordering survives essentially any
    weighting of the four cost axes."""
    model = CostModel()

    # -- (a) held-out (paraphrased) instruction wording --------------------
    std = build_benchmark()
    par = build_benchmark(paraphrase=True)
    acc = [100.0 * estimator_accuracy(std, model)["accuracy"],
           100.0 * estimator_accuracy(par, model)["accuracy"]]
    e3s = run_policies([E3Agent(model)], std, model)
    e3p = run_policies([E3Agent(model)], par, model)
    succ = [100.0 * e3s.success.mean(), 100.0 * e3p.success.mean()]
    cost = [float(e3s.scalar_cost.mean()), float(e3p.scalar_cost.mean())]

    # -- (b) Monte-Carlo cost-weight sensitivity ---------------------------
    ws = weight_sensitivity(df, n_samples=4000, seed=20260712, target="E3")
    red_mcf = np.asarray(ws["raw"]["MaxContextFirst"])
    red_rar = np.asarray(ws["raw"]["AdaptiveRetrieval"])
    cheapest = 100.0 * ws["E3_cheapest_frac"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.4, 4.0),
                                   gridspec_kw={"wspace": 0.34})

    # (a) grouped bars: estimator accuracy + E3 success; cost on twin axis.
    _despine(axA)
    axA.set_axisbelow(True)
    axA.grid(axis="y", linestyle=":", linewidth=0.6, color=GRIDC)
    xg = np.arange(2)
    w = 0.34
    axA.bar(xg - w / 2, acc, w, color=COLORS["AdaptiveRetrieval"],
            edgecolor="white", linewidth=0.8, label="Estimator accuracy", zorder=3)
    axA.bar(xg + w / 2, succ, w, color=COLORS["E3"], edgecolor="white",
            linewidth=0.8, label="E3 task success", zorder=3)
    for xx, a in zip(xg - w / 2, acc):
        axA.text(xx, a + 1.5, f"{a:.1f}%", ha="center", va="bottom",
                 fontsize=8.2, color=COLORS["AdaptiveRetrieval"], fontweight="bold")
    for xx, s in zip(xg + w / 2, succ):
        axA.text(xx, s + 1.5, f"{s:.0f}%", ha="center", va="bottom",
                 fontsize=8.2, color=COLORS["E3"], fontweight="bold")
    axA.set_xticks(xg)
    axA.set_xticklabels(["Original\nwording", "Paraphrased\n(held-out)"])
    axA.set_ylabel("Percent")
    axA.set_ylim(0, 118)
    axA.set_title("(a) Break the estimator's cues,\nE3 keeps its success")

    axA2 = axA.twinx()
    axA2.spines["top"].set_visible(False)
    axA2.plot(xg, cost, "-D", color=COLORS["MaxContextFirst"], markersize=7,
              linewidth=1.8, zorder=6, label="E3 mean cost $C$")
    for xx, c in zip(xg, cost):
        axA2.text(xx + 0.06, c, f"{c:.1f}", ha="left", va="center",
                  fontsize=8.2, color=COLORS["MaxContextFirst"], fontweight="bold")
    axA2.set_ylabel("E3 mean cost  $C$", color=COLORS["MaxContextFirst"])
    axA2.tick_params(axis="y", labelcolor=COLORS["MaxContextFirst"])
    axA2.set_ylim(0, max(cost) * 1.9)
    axA.annotate("under-scoping doubles,\nbut Expand still verifies every edit",
                 xy=(1 - w / 2, acc[1]), xytext=(0.15, 40),
                 fontsize=8.0, color=INK, ha="left",
                 arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1,
                                 connectionstyle="arc3,rad=0.2"))
    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axA2.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.8,
               loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.01))

    # (b) distribution of E3's cost reduction across random weightings.
    _despine(axB)
    axB.set_axisbelow(True)
    axB.grid(axis="y", linestyle=":", linewidth=0.6, color=GRIDC)
    bins = np.linspace(-10, 100, 56)
    axB.hist(red_rar, bins=bins, color=COLORS["AdaptiveRetrieval"], alpha=0.75,
             edgecolor="white", linewidth=0.3, label="vs. Adaptive Retrieval", zorder=3)
    axB.hist(red_mcf, bins=bins, color=COLORS["MaxContextFirst"], alpha=0.75,
             edgecolor="white", linewidth=0.3, label="vs. Max-Context-First", zorder=3)
    axB.axvline(0, color=INK, linestyle="-", linewidth=0.9, zorder=4)
    for arr, c in [(red_rar, COLORS["AdaptiveRetrieval"]),
                   (red_mcf, COLORS["MaxContextFirst"])]:
        axB.axvline(np.median(arr), color=c, linestyle="--", linewidth=1.3, zorder=5)
    axB.set_xlabel("E3 cost reduction across 4000 random weightings (%)")
    axB.set_ylabel("Number of weightings")
    axB.set_title("(b) The cost ordering is\nweight-robust")
    axB.text(0.5, 0.94, f"E3 is the cheapest 100%-success\npolicy in {cheapest:.1f}% of weightings",
             transform=axB.transAxes, ha="center", va="top", fontsize=8.4,
             fontweight="bold", color=INK,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#f3f3f3", edgecolor="none"))
    axB.legend(frameon=False, fontsize=8.0, loc="center right")

    fig.savefig(FIGS / "Fig6.pdf")
    plt.close(fig)


# ===========================================================================
# Graphical abstract
# ===========================================================================
def graphical_abstract(df: pd.DataFrame) -> None:
    overall = df.groupby("policy").agg(
        cost=("scalar_cost", "mean"), success=("success", "mean")).reset_index()
    # ACRR is defined over successful runs only (mirrors the tables).
    acrr_so = df[df.success == 1].groupby("policy").acrr.mean()
    overall["acrr"] = overall.policy.map(acrr_so)
    by = df.groupby(["policy", "level"]).acrr.mean().reset_index()
    cmin = df["c_min"].mean()

    fig = plt.figure(figsize=(9.6, 4.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.3)
    axL = fig.add_subplot(gs[0])
    axR = fig.add_subplot(gs[1])
    fig.suptitle("Estimate → Execute → Expand:  match the strongest baseline's "
                 "success at a fraction of the cost",
                 fontsize=11.5, fontweight="bold", y=1.03)

    # left: cost bars + success/ACRR annotations
    _despine(axL)
    axL.grid(axis="y", linestyle=":", linewidth=0.6, color=GRIDC)
    axL.set_axisbelow(True)
    xpos = np.arange(len(POLICIES))
    costs = [float(overall[overall.policy == p].cost.iloc[0]) for p in POLICIES]
    bars = axL.bar(xpos, costs, color=[COLORS[p] for p in POLICIES],
                   edgecolor="white", width=0.62, linewidth=1.0, zorder=3)
    axL.axhline(cmin, color=COLORS["Oracle"], linestyle="--", linewidth=1.1, zorder=2)
    axL.text(2.42, cmin + 2, r"oracle $C_{\min}$", ha="right", va="bottom",
             fontsize=8, color=COLORS["Oracle"])
    for p, b in zip(POLICIES, bars):
        row = overall[overall.policy == p].iloc[0]
        axL.text(b.get_x() + b.get_width() / 2, b.get_height() + 3,
                 f"{100*row.success:.0f}% solved\nACRR = {row.acrr:.2f}",
                 ha="center", va="bottom", fontsize=8.6, fontweight="bold",
                 color=COLORS[p])
    axL.set_xticks(xpos)
    axL.set_xticklabels([PRETTY[p] for p in POLICIES])
    axL.set_ylabel("Mean execution cost  $C$")
    axL.set_ylim(0, max(costs) * 1.34)
    axL.set_title("Same task success, far less effort", fontsize=10.4)

    # right: redundancy largest on the simplest tasks
    _despine(axR)
    axR.grid(axis="y", linestyle=":", linewidth=0.6, color=GRIDC)
    axR.set_axisbelow(True)
    levels = [1, 2, 3]
    xr = np.arange(3)
    w = 0.38
    for i, pol in enumerate(["MaxContextFirst", "E3"]):
        vals = [float(by[(by.policy == pol) & (by.level == lv)].acrr.iloc[0])
                for lv in levels]
        axR.bar(xr + (i - 0.5) * w, [max(v, 1e-2) for v in vals], w,
                label=PRETTY[pol], color=COLORS[pol], edgecolor="white",
                linewidth=0.8, zorder=3)
        for xx, vv in zip(xr + (i - 0.5) * w, vals):
            axR.text(xx, max(vv, 1e-2) * 1.06, f"{vv:.1f}", ha="center",
                     va="bottom", fontsize=7.4, color=COLORS[pol], fontweight="bold")
    axR.set_yscale("log")
    axR.set_xticks(xr)
    axR.set_xticklabels(["L1\nsingle-file", "L2\ncross-file", "L3\nrepo-level"])
    axR.set_ylabel("Mean ACRR (log)")
    axR.set_ylim(0.1, 65)
    axR.set_title("Redundancy is largest on the simplest tasks", fontsize=10.4)
    axR.legend(frameon=False, fontsize=8.2, loc="upper right")

    fig.savefig(FIGS / "grabs.pdf")
    plt.close(fig)


def main() -> None:
    _rc()
    FIGS.mkdir(parents=True, exist_ok=True)
    df = _load()
    fig1_schematic()
    fig2_acrr_by_level(df)
    fig3_dashboard(df)
    fig5_anatomy()
    fig6_robustness(df)
    graphical_abstract(df)
    print(f"Figures written to {FIGS}: Fig1, Fig2, Fig3, Fig5, Fig6, grabs")


if __name__ == "__main__":
    main()
