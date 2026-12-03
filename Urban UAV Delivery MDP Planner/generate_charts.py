"""
Generate crisp, publication-quality PNG figures from ./results/experiment_summary.json
for slides, Canvas submission, and README documentation.

Requires matplotlib (e.g., via Anaconda: D:\\Anaconda\\python.exe generate_charts.py).
Core MDP experiments in run_experiments.py require ZERO external libraries.
"""

import json
import os
import sys

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np
except ImportError:
    print(
        "matplotlib/numpy not found in this Python interpreter.\n"
        "Run with an environment containing matplotlib (e.g. Anaconda Python), "
        "or view the pre-generated PNG figures in ./results/figures/."
    )
    sys.exit(1)

from uav_mdp import MDPConfig, UrbanUAVMDP, build_astar_policy, get_map, value_iteration

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean visual styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})

C_MDP = "#0ea5e9"       # Sky / Cyan-Blue
C_MDP_DARK = "#0369a1"
C_ASTAR = "#f43f5e"     # Coral Red
C_GREEDY = "#f59e0b"    # Amber
C_GREEN = "#10b981"     # Emerald
C_SLATE = "#1e293b"
C_MUTED = "#64748b"

ARROWS = {"N": (0, -0.32), "S": (0, 0.32), "E": (0.32, 0), "W": (-0.32, 0)}


def _trace_intended_path(grid_map, policy, max_steps=35):
    deltas = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
    cur = grid_map.start
    path = [cur]
    seen = {cur}
    for _ in range(max_steps):
        if grid_map.is_terminal(cur):
            break
        a = policy[cur]
        dr, dc = deltas[a]
        nr, nc = cur[0] + dr, cur[1] + dc
        nxt = (nr, nc) if grid_map.is_passable(nr, nc) else cur
        path.append(nxt)
        if nxt in seen:
            break
        seen.add(nxt)
        cur = nxt
    return path


def fig1_map_policy_values():
    gmap = get_map("downtown_canyon")
    mdp = UrbanUAVMDP(gmap, MDPConfig())
    vi_res = value_iteration(mdp, record_history=False)
    V = vi_res["values"]
    pi_mdp = vi_res["policy"]
    pi_astar = build_astar_policy(gmap)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=200)
    fig.suptitle(
        "Downtown Wind Canyon: Optimal MDP Policy vs. Deterministic A* Shortest Path",
        fontsize=14, fontweight="bold", color=C_SLATE, y=0.98
    )

    vals_nonterm = [V[s] for s in mdp.non_terminal_states]
    vmin, vmax = min(vals_nonterm), max(vals_nonterm)
    cmap = plt.get_cmap("YlGnBu")

    panels = [
        (
            axes[0],
            "MDP Optimal Policy pi* (Value Iteration)\n100.0% Delivery | 0.0% Crash | V*(s0) = +30.27",
            pi_mdp,
            True,
            C_GREEN,
            "MDP Safe Riverfront Corridor",
        ),
        (
            axes[1],
            "Deterministic A* Replanner (Ignores Wind)\n41.2% Delivery | 58.8% Crash | V(s0) = -26.07",
            pi_astar,
            False,
            C_ASTAR,
            "A* Risky Wind Canyon Shortcut",
        ),
    ]

    for ax, title, pol, show_vals, path_color, path_label in panels:
        ax.set_xlim(-0.5, gmap.cols - 0.5)
        ax.set_ylim(gmap.rows - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=11, fontweight="bold", color=C_SLATE, pad=10)
        ax.set_xticks(range(gmap.cols))
        ax.set_yticks(range(gmap.rows))
        ax.set_xlabel("City Grid Column (West -> East)", fontsize=9.5, color=C_MUTED)
        ax.set_ylabel("City Grid Row (North -> South)", fontsize=9.5, color=C_MUTED)
        ax.tick_params(colors=C_MUTED, labelsize=8.5)

        for r in range(gmap.rows):
            for c in range(gmap.cols):
                ct = gmap.cell_type(r, c)
                if ct == "B":
                    fc, ec = "#334155", "#1e293b"
                elif ct == "G":
                    fc, ec = "#10b981", "#047857"
                elif ct == "X":
                    fc, ec = "#ef4444", "#b91c1c"
                elif show_vals:
                    norm = (V[(r, c)] - vmin) / max(1e-9, (vmax - vmin))
                    fc = cmap(0.12 + 0.78 * norm)
                    ec = "#f59e0b" if ct == "W" else "#cbd5e1"
                else:
                    fc = "#fef3c7" if ct == "W" else "#f1f5f9"
                    ec = "#f59e0b" if ct == "W" else "#cbd5e1"

                lw = 1.8 if ct == "W" else 0.8
                rect = patches.Rectangle(
                    (c - 0.48, r - 0.48), 0.96, 0.96,
                    facecolor=fc, edgecolor=ec, linewidth=lw, zorder=1
                )
                ax.add_patch(rect)

                if ct == "B":
                    ax.text(c, r, "TOWER", ha="center", va="center", fontsize=6.5, color="#94a3b8", fontweight="bold")
                elif ct == "G":
                    ax.text(c, r - 0.14, "HELIPAD", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
                    ax.text(c, r + 0.16, "+100", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
                elif ct == "X":
                    ax.text(c, r - 0.14, "HAZARD", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
                    ax.text(c, r + 0.16, "-100", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
                else:
                    if ct == "S":
                        ax.text(c, r - 0.31, "DEPOT", ha="center", va="center", fontsize=6.0, color="#0f172a", fontweight="bold",
                                bbox=dict(boxstyle="round,pad=0.12", fc="#fde047", ec="#ca8a04", lw=0.7), zorder=5)
                    elif ct == "W":
                        ax.text(c, r - 0.34, "WIND", ha="center", va="center", fontsize=5.6, color="#92400e", fontweight="bold", zorder=4)

                    # Policy arrow
                    a = pol[(r, c)]
                    dx, dy = ARROWS[a]
                    arrow_color = "#ffffff" if (show_vals and (V[(r, c)] - vmin) / max(1e-9, vmax - vmin) > 0.62) else "#0f172a"
                    ax.annotate(
                        "", xy=(c + dx, r + dy), xytext=(c - dx * 0.45, r - dy * 0.45),
                        arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.22", color=arrow_color, lw=1.6),
                        zorder=4
                    )
                    if show_vals:
                        txt_color = "#ffffff" if (V[(r, c)] - vmin) / max(1e-9, vmax - vmin) > 0.62 else "#0f172a"
                        ax.text(c, r + 0.34, f"{V[(r, c)]:.1f}", ha="center", va="center", fontsize=6.4, color=txt_color, fontweight="bold", zorder=4)

        # Highlight intended trajectory from Start
        path = _trace_intended_path(gmap, pol)
        xs = [p[1] for p in path]
        ys = [p[0] for p in path]
        ax.plot(xs, ys, color=path_color, lw=3.2, alpha=0.85, linestyle="-", zorder=6, label=path_label)
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    # Highlight walkthrough cell (3,4) on Panel 1
    rect_wt = patches.Rectangle((4 - 0.48, 3 - 0.48), 0.96, 0.96, facecolor="none", edgecolor="#facc15", lw=2.8, linestyle="--", zorder=8)
    axes[0].add_patch(rect_wt)
    axes[0].text(4, 3 - 0.56, "Walkthrough (3,4): Wall-Bounce N!", ha="center", va="bottom",
                 fontsize=7.5, fontweight="bold", color="#b45309",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#fef9c3", ec="#eab308", lw=0.9), zorder=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIG_DIR, "fig1_map_policy_values.png")
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def fig2_vi_vs_pi_convergence(summary):
    dc = summary["maps"]["downtown_canyon"]
    deltas = dc["vi"]["deltas"]
    pol_conv = dc["vi"]["policy_converged_iter"]
    val_conv = dc["vi"]["iterations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=200)
    fig.suptitle(
        "MDP Algorithm Convergence: Value Iteration vs. Policy Iteration (CPS 4801 Lec 5-6)",
        fontsize=13.5, fontweight="bold", color=C_SLATE, y=0.98
    )

    # Panel A: VI Bellman residual + Policy vs Value convergence gap
    iters = list(range(1, len(deltas) + 1))
    ax1.semilogy(iters, deltas, color=C_MDP, lw=2.4, label=r"Bellman residual $\|V_k - V_{k-1}\|_\infty$")
    ax1.axvline(pol_conv, color=C_GREEN, ls="--", lw=2.0, label=f"Optimal Policy pi* Fixed (Iter {pol_conv})")
    ax1.axvline(val_conv, color=C_ASTAR, ls=":", lw=2.0, label=f"Values Converged < 1e-6 (Iter {val_conv})")
    ax1.axvspan(pol_conv, val_conv, color="#fef3c7", alpha=0.45, label=f"82.7% iterations refining decimals")
    ax1.set_title("Downtown Wind Canyon: Policy Converges Long Before Values", fontsize=10.5, fontweight="bold", color=C_SLATE)
    ax1.set_xlabel("Value Iteration Sweep k", fontsize=9.5)
    ax1.set_ylabel("Max Bellman Residual (log scale)", fontsize=9.5)
    ax1.grid(True, which="both", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.95)

    # Panel B: Q-Backups across all 3 maps (VI vs PI Linear)
    map_ids = ["downtown_canyon", "harbor_storm", "skyline_maze"]
    labels = ["Downtown\nWind Canyon", "Harbor Bridge\nStorm", "Midtown\nSkyline Maze"]
    vi_backups = [summary["maps"][m]["vi"]["total_q_backups"] for m in map_ids]
    pi_backups = [summary["maps"][m]["pi_linear"]["total_q_backups"] for m in map_ids]
    vi_iters = [summary["maps"][m]["vi"]["iterations"] for m in map_ids]
    pi_iters = [summary["maps"][m]["pi_linear"]["outer_iterations"] for m in map_ids]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, vi_backups, w, color=C_MDP, edgecolor="#0284c7", label="Value Iteration (Total Q-Backups)")
    b2 = ax2.bar(x + w / 2, pi_backups, w, color=C_GREEN, edgecolor="#059669", label="Policy Iteration - Linear Eval (Q-Backups)")

    for bar, it in zip(b1, vi_iters):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 380, f"{h:,}\n({it} iters)",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_MDP_DARK)
    for bar, it in zip(b2, pi_iters):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 380, f"{h:,}\n({it} outer)",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#047857")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylim(0, max(vi_backups) * 1.22)
    ax2.set_ylabel("Total Bellman Q-Backups", fontsize=9.5)
    ax2.set_title("Computational Work Across All 3 City Scenarios", fontsize=10.5, fontweight="bold", color=C_SLATE)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "fig2_vi_vs_pi_convergence.png")
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def fig3_policy_mc_comparison(summary):
    map_ids = ["downtown_canyon", "harbor_storm", "skyline_maze"]
    labels = ["Downtown\nWind Canyon", "Harbor Bridge\nStorm", "Midtown\nSkyline Maze"]
    pol_names = ["MDP Optimal (pi*)", "Deterministic A*", "Greedy Manhattan"]
    colors = [C_GREEN, C_ASTAR, C_GREEDY]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=200)
    fig.suptitle(
        "Quantitative Policy Comparison Across 3 Urban Maps (2,000 Seeded Monte Carlo Flights Each)",
        fontsize=13.2, fontweight="bold", color=C_SLATE, y=0.98
    )

    x = np.arange(len(labels))
    w = 0.26

    # Panel A: Delivery Success Rate (%)
    for i, (pname, col) in enumerate(zip(pol_names, colors)):
        vals = [summary["maps"][m]["policy_evaluation"][pname]["delivery_rate"] * 100.0 for m in map_ids]
        bars = ax1.bar(x + (i - 1) * w, vals, w, color=col, alpha=0.92, label=pname)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_SLATE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Successful Delivery Rate (%)", fontsize=9.5)
    ax1.set_title("Delivery Success Rate (Higher = Safer)", fontsize=10.5, fontweight="bold", color=C_SLATE)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    # Panel B: Expected Discounted Return V(s0) with MC error bars
    for i, (pname, col) in enumerate(zip(pol_names, colors)):
        mc_means = [summary["maps"][m]["policy_evaluation"][pname]["mean_discounted_return"] for m in map_ids]
        mc_ses = [summary["maps"][m]["policy_evaluation"][pname]["se_discounted_return"] * 1.96 for m in map_ids]
        bars = ax2.bar(x + (i - 1) * w, mc_means, w, yerr=mc_ses, capsize=3, color=col, alpha=0.92, label=pname)
        for bar, v in zip(bars, mc_means):
            offset = 2.6 if v >= 0 else -5.2
            ax2.text(bar.get_x() + bar.get_width() / 2, v + offset, f"{v:+.1f}",
                     ha="center", va="bottom" if v >= 0 else "top", fontsize=8.0, fontweight="bold", color=C_SLATE)

    ax2.axhline(0, color=C_SLATE, lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylim(-38, 56)
    ax2.set_ylabel("Mean Discounted Return V(s0) (+/- 95% CI)", fontsize=9.5)
    ax2.set_title("Expected Discounted Utility at Depot s0", fontsize=10.5, fontweight="bold", color=C_SLATE)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "fig3_policy_mc_comparison.png")
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def fig4_wind_living_sensitivity(summary):
    ws_data = summary["wind_sweep"]
    lr_data = summary["living_reward_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=200)
    fig.suptitle(
        "Sensitivity Analysis & Optimal Policy Phase Transitions (Downtown Wind Canyon)",
        fontsize=13.5, fontweight="bold", color=C_SLATE, y=0.98
    )

    # Panel A: Wind Intensity Sweep
    wind_pct = [d["wind_canyon_noise"] * 100.0 for d in ws_data]
    mdp_v0 = [d["mdp_exact_v0"] for d in ws_data]
    astar_v0 = [d["astar_exact_v0"] for d in ws_data]
    mdp_deliv = [d["mdp_delivery_rate"] for d in ws_data]
    astar_deliv = [d["astar_delivery_rate"] for d in ws_data]

    ax1.plot(wind_pct, mdp_v0, "o-", color=C_GREEN, lw=2.5, ms=6.5, label="MDP Optimal V*(s0)")
    ax1.plot(wind_pct, astar_v0, "s--", color=C_ASTAR, lw=2.3, ms=6.0, label="Deterministic A* V(s0)")
    ax1.axhline(0, color="#94a3b8", lw=0.9, ls=":")
    ax1.axvline(10.0, color=C_MDP_DARK, lw=1.6, ls="--", alpha=0.85)
    ax1.annotate(
        "Policy Flips:\nShortcut -> Safe Corridor\n(Canyon Wind >= 10%)",
        xy=(10.0, 34.5), xytext=(20.0, 42.0),
        arrowprops=dict(arrowstyle="->", color=C_MDP_DARK, lw=1.5),
        fontsize=8.3, fontweight="bold", color=C_MDP_DARK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#e0f2fe", ec=C_MDP_DARK, lw=0.8)
    )
    ax1.annotate(
        f"At 40% Wind:\nMDP: {mdp_deliv[5]:.0f}% deliv (+30.3)\nA*: {astar_deliv[5]:.1f}% deliv (-26.1)",
        xy=(40.0, -26.1), xytext=(39.0, -5.0),
        arrowprops=dict(arrowstyle="->", color=C_ASTAR, lw=1.5),
        fontsize=8.2, fontweight="bold", color="#9f1239",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ffe4e6", ec=C_ASTAR, lw=0.8)
    )
    ax1.set_title("Effect of Wind Canyon Turbulence on Expected Utility", fontsize=10.5, fontweight="bold", color=C_SLATE)
    ax1.set_xlabel("Wind Canyon Drift Probability (%)", fontsize=9.5)
    ax1.set_ylabel("Exact Expected Discounted Utility V(s0)", fontsize=9.5)
    ax1.set_ylim(-60, 65)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.95)

    # Panel B: Living Reward (Battery Cost) 3-Phase Transition
    lrs = [abs(d["living_reward"]) for d in lr_data]
    crash = [d["mdp_crash_rate"] for d in lr_data]
    actions = [d["junction_3_1_action"] for d in lr_data]

    ax2.axvspan(0, 10.0, color="#dcfce7", alpha=0.55, label="Phase 1: Ultra-Safe Buffer (pi*(3,1)=W, 0% Crash)")
    ax2.axvspan(10.0, 18.0, color="#fef9c3", alpha=0.65, label="Phase 2: Tighter Safe Corridor (pi*(3,1)=N, ~5.5% Crash)")
    ax2.axvspan(18.0, 26.0, color="#fee2e2", alpha=0.60, label="Phase 3: Emergency Canyon Shortcut (pi*(3,1)=E, ~50% Crash)")
    ax2.plot(lrs, crash, "o-", color=C_SLATE, lw=2.5, ms=7.0, zorder=5)

    for lr_val, cr_val, act in zip(lrs, crash, actions):
        if lr_val in (1.0, 12.0, 20.0):
            ax2.annotate(
                f"r={-lr_val:.0f}\npi*={act}\n({cr_val:.1f}%)",
                xy=(lr_val, cr_val),
                xytext=(lr_val + (1.2 if lr_val < 18 else -3.8), cr_val + (11 if cr_val < 40 else -14)),
                arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=1.2),
                fontsize=8.0, fontweight="bold", color=C_SLATE,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#64748b", lw=0.8),
                zorder=6
            )

    ax2.set_title("Battery Cost (Living Reward) 3-Phase Policy Transition", fontsize=10.5, fontweight="bold", color=C_SLATE)
    ax2.set_xlabel("Per-Step Battery Cost |r_living|", fontsize=9.5)
    ax2.set_ylabel("MDP Policy Crash Rate (%)", fontsize=9.5)
    ax2.set_xlim(0, 26)
    ax2.set_ylim(-4, 66)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "fig4_wind_living_sensitivity.png")
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    summary_path = os.path.join(RESULTS_DIR, "experiment_summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    fig1_map_policy_values()
    fig2_vi_vs_pi_convergence(summary)
    fig3_policy_mc_comparison(summary)
    fig4_wind_living_sensitivity(summary)
    print("All 4 publication figures generated successfully!")


if __name__ == "__main__":
    main()
