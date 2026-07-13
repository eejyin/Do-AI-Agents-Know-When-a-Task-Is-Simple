"""Engineering case study: the initial-operating-point analogy.

E3 argues that an agent should first estimate a good *initial operating point*
for a task and then take a short, stable path to the solution -- rather than
searching the whole space.  This mirrors how a power-flow solver seeds
Newton-Raphson (NR) with a flat start or a DC-estimated point before iterating
to the AC solution: a better initial point yields fewer iterations and more
reliable convergence, even though it is not itself the answer.

This script implements a compact polar-form NR power flow for a 3-bus system,
then measures how the number of NR iterations (and convergence reliability)
depends on the quality of the initial point.  The resulting curve is the
power-system counterpart of "fewer agent actions when the task state is well
estimated."  It writes ``results/power_flow.csv`` and ``figs/Fig4.pdf``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _figs_dir() -> Path:
    """Write Fig4 into the manuscript's own ``figs/`` folder when present."""
    for sub in sorted(ROOT.iterdir()):
        if sub.is_dir() and (sub / "main.tex").exists():
            return sub / "figs"
    return ROOT / "figs"


FIGS = _figs_dir()

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "axes.edgecolor": "#4d4d4d", "figure.dpi": 150,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "mathtext.default": "regular"})

# ---------------------------------------------------------------------------
# 3-bus test system (bus 0 = slack). Series impedances only.
# ---------------------------------------------------------------------------
V_SLACK = 1.05
LINES = [(0, 1, 0.02 + 0.06j), (0, 2, 0.03 + 0.09j), (1, 2, 0.025 + 0.075j)]
# Specified injections at PQ buses 1 and 2 (loads => negative injection).
P_SP = np.array([-0.5, -0.6])
Q_SP = np.array([-0.2, -0.25])
N = 3
PQ = [1, 2]


def build_ybus() -> np.ndarray:
    Y = np.zeros((N, N), dtype=complex)
    for i, j, z in LINES:
        y = 1.0 / z
        Y[i, i] += y
        Y[j, j] += y
        Y[i, j] -= y
        Y[j, i] -= y
    return Y


YBUS = build_ybus()
G = YBUS.real
B = YBUS.imag


def _pq_injections(theta: np.ndarray, V: np.ndarray):
    P = np.zeros(N)
    Q = np.zeros(N)
    for i in range(N):
        for k in range(N):
            ang = theta[i] - theta[k]
            P[i] += V[i] * V[k] * (G[i, k] * np.cos(ang) + B[i, k] * np.sin(ang))
            Q[i] += V[i] * V[k] * (G[i, k] * np.sin(ang) - B[i, k] * np.cos(ang))
    return P, Q


def _jacobian(theta, V, P, Q):
    idx = PQ
    n = len(idx)
    H = np.zeros((n, n)); Np = np.zeros((n, n))
    M = np.zeros((n, n)); L = np.zeros((n, n))
    for a, i in enumerate(idx):
        for b, j in enumerate(idx):
            if i == j:
                H[a, b] = -Q[i] - B[i, i] * V[i] ** 2
                Np[a, b] = P[i] / V[i] + G[i, i] * V[i]
                M[a, b] = P[i] - G[i, i] * V[i] ** 2
                L[a, b] = Q[i] / V[i] - B[i, i] * V[i]
            else:
                ang = theta[i] - theta[j]
                H[a, b] = V[i] * V[j] * (G[i, j] * np.sin(ang) - B[i, j] * np.cos(ang))
                Np[a, b] = V[i] * (G[i, j] * np.cos(ang) + B[i, j] * np.sin(ang))
                M[a, b] = -V[i] * V[j] * (G[i, j] * np.cos(ang) + B[i, j] * np.sin(ang))
                L[a, b] = V[i] * (G[i, j] * np.sin(ang) - B[i, j] * np.cos(ang))
    return np.block([[H, Np], [M, L]])


def nr_power_flow(theta0, V0, tol=1e-10, max_iter=50):
    theta = theta0.copy()
    V = V0.copy()
    for it in range(1, max_iter + 1):
        P, Q = _pq_injections(theta, V)
        dP = P_SP - P[PQ]
        dQ = Q_SP - Q[PQ]
        mismatch = np.concatenate([dP, dQ])
        if np.max(np.abs(mismatch)) < tol:
            return theta, V, it - 1, True
        J = _jacobian(theta, V, P, Q)
        try:
            dx = np.linalg.solve(J, mismatch)
        except np.linalg.LinAlgError:
            return theta, V, it, False
        n = len(PQ)
        theta[PQ] += dx[:n]
        V[PQ] += dx[n:]
        if np.any(V[PQ] < 0.2) or np.any(V[PQ] > 2.0):
            return theta, V, it, False
    return theta, V, max_iter, False


def flat_start():
    theta = np.zeros(N)
    V = np.ones(N); V[0] = V_SLACK
    return theta, V


def dc_start():
    """DC power-flow angle estimate (a cheap, structured initial point)."""
    idx = PQ
    Bp = np.zeros((len(idx), len(idx)))
    # Build reduced -B (susceptance) matrix for the PQ buses.
    Bfull = -B
    for a, i in enumerate(idx):
        for b, j in enumerate(idx):
            Bp[a, b] = Bfull[i, j]
    theta = np.zeros(N)
    theta_pq = np.linalg.solve(Bp, P_SP)
    for a, i in enumerate(idx):
        theta[i] = theta_pq[a]
    V = np.ones(N); V[0] = V_SLACK
    return theta, V


def basin_scan(theta1_star, V1_star, n=61, theta_span=1.35, v_lo=0.3, v_hi=1.75):
    """Iterations-to-converge over a 2-D slice of initial points for bus 2.

    Bus-1 state is held at its solved value; the initial guess for bus 2 is
    swept across a ``(theta2, |V2|)`` grid.  Cells that fail to converge are
    left as ``NaN``.  The result visualises the *basin of attraction* -- the
    region of initial operating points from which Newton-Raphson converges --
    the numerical counterpart of an agent's task-state estimate landing in a
    workable region rather than an unstructured, divergence-prone one.
    """
    thetas = np.linspace(-theta_span, theta_span, n)
    vs = np.linspace(v_lo, v_hi, n)
    Z = np.full((n, n), np.nan)
    for a, v2 in enumerate(vs):
        for b, th2 in enumerate(thetas):
            theta = np.zeros(N); theta[1] = theta1_star; theta[2] = th2
            V = np.ones(N); V[0] = V_SLACK; V[1] = V1_star; V[2] = v2
            _, _, it, ok = nr_power_flow(theta, V)
            if ok:
                Z[a, b] = it
    return thetas, vs, Z


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    # Ground-truth solution and reference states.
    theta_flat, V_flat = flat_start()
    theta_star, V_star, it_flat, ok_flat = nr_power_flow(theta_flat, V_flat)
    x_star = np.concatenate([theta_star[PQ], V_star[PQ]])

    theta_dc, V_dc = dc_start()
    _, _, it_dc, ok_dc = nr_power_flow(theta_dc, V_dc)
    e_dc = np.linalg.norm(np.concatenate([theta_dc[PQ], V_dc[PQ]]) - x_star)
    e_flat = np.linalg.norm(np.concatenate([theta_flat[PQ], V_flat[PQ]]) - x_star)

    print(f"Converged solution: theta(deg)={np.degrees(theta_star[PQ])}, |V|={V_star[PQ]}")
    print(f"Flat start:  error={e_flat:.3f}, iterations={it_flat}, converged={ok_flat}")
    print(f"DC warm start: error={e_dc:.3f}, iterations={it_dc}, converged={ok_dc}")

    # Sweep initial-point error: random perturbations of controlled norm.
    rng = np.random.default_rng(20260712)
    errors = np.linspace(0.0, 2.4, 13)
    K = 40
    rows = []
    for e in errors:
        iters, succ = [], []
        for _ in range(K):
            d = rng.standard_normal(4)
            d = d / np.linalg.norm(d) * e
            x0 = x_star + d
            th = np.zeros(N); th[0] = 0.0; th[PQ] = x0[:2]
            Vv = np.ones(N); Vv[0] = V_SLACK; Vv[PQ] = x0[2:]
            _, _, it, ok = nr_power_flow(th, Vv)
            if ok:
                iters.append(it)
            succ.append(ok)
        rows.append({
            "init_error": e,
            "mean_iters": float(np.mean(iters)) if iters else np.nan,
            "success_rate": 100.0 * np.mean(succ),
        })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "power_flow.csv", index=False)
    print("\nInitial-point sweep:\n", df.to_string(index=False))

    # ----- Figure 4: sweep (left) + basin of attraction (right) -----------
    th2_grid, v2_grid, Z = basin_scan(theta_star[1], V_star[1])
    Zm = np.ma.masked_invalid(Z)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.8, 3.9),
                                   gridspec_kw={"wspace": 0.34})

    # (a) iterations + convergence reliability vs initial-point error
    axA.spines["top"].set_visible(False)
    axA.grid(True, linestyle=":", linewidth=0.6, color="#d7d7d7")
    axA.set_axisbelow(True)
    axA.axvspan(0, max(e_flat, e_dc) + 0.06, color="#1a9850", alpha=0.07, zorder=0)
    axA.plot(df.init_error, df.mean_iters, "-o", color="#2166ac",
             markersize=4.5, linewidth=1.9, label="NR iterations", zorder=4)
    axA.set_xlabel(r"Initial-point error  $\|x_0 - x^\ast\|$")
    axA.set_ylabel("Mean NR iterations", color="#2166ac")
    axA.tick_params(axis="y", labelcolor="#2166ac")
    axA.set_ylim(0, float(np.nanmax(df.mean_iters)) * 1.28)
    axA.axvline(e_flat, color="#1a9850", linestyle="--", linewidth=1.1)
    axA.axvline(e_dc, color="#d6604d", linestyle="--", linewidth=1.1)
    axA.annotate("flat &\nDC warm start", (max(e_flat, e_dc), axA.get_ylim()[1] * 0.9),
                 color="#1a9850", fontsize=7.8, ha="left",
                 va="top", xytext=(6, 0), textcoords="offset points")

    axA2 = axA.twinx()
    axA2.spines["top"].set_visible(False)
    axA2.plot(df.init_error, df.success_rate, "-s", color="#b2182b",
              markersize=4, alpha=0.8, linewidth=1.7, label="convergence rate")
    axA2.set_ylabel("Convergence rate (%)", color="#b2182b")
    axA2.tick_params(axis="y", labelcolor="#b2182b")
    axA2.set_ylim(0, 105)
    axA.set_title("(a) Better initial point → fewer iterations, safer convergence",
                  fontsize=9.8)

    # (b) basin of attraction: a 2-D slice of initial operating points
    cmap = plt.cm.viridis.copy()
    cmap.set_bad("#ececec")
    pc = axB.pcolormesh(np.degrees(th2_grid), v2_grid, Zm, cmap=cmap,
                        shading="auto", vmin=2, vmax=12)
    cb = fig.colorbar(pc, ax=axB, pad=0.02)
    cb.set_label("NR iterations to converge", fontsize=8.5)
    axB.scatter([], [], marker="s", s=42, color="#ececec", edgecolor="#999",
                label="diverged")
    axB.scatter(np.degrees(theta_star[2]), V_star[2], marker="*", s=260,
                color="white", edgecolor="black", linewidth=1.1, zorder=6,
                label=r"solution $x^\ast$")
    axB.scatter(0.0, 1.0, marker="o", s=58, color="#1a9850", edgecolor="white",
                linewidth=1.0, zorder=6, label="flat start")
    axB.scatter(np.degrees(theta_dc[2]), 1.0, marker="D", s=46, color="#d6604d",
                edgecolor="white", linewidth=1.0, zorder=6, label="DC start")
    axB.set_xlabel(r"initial $\theta_2$  (deg)")
    axB.set_ylabel(r"initial $|V_2|$  (pu)")
    axB.set_title("(b) Basin of attraction (bus-2 slice)", fontsize=9.8)
    axB.legend(frameon=True, framealpha=0.92, fontsize=7.3, loc="lower left",
               facecolor="white", edgecolor="#cccccc")

    fig.savefig(FIGS / "Fig4.pdf")
    plt.close(fig)
    print(f"\nWrote {RESULTS / 'power_flow.csv'} and {FIGS / 'Fig4.pdf'}")


if __name__ == "__main__":
    main()
