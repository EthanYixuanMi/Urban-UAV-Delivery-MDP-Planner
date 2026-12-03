"""
Reproducible experiment suite for Urban UAV Delivery MDP Planner (CPS 4801).

Runs with pure Python standard library (zero external dependencies):
  1. Compares Value Iteration vs. Policy Iteration across all 3 city maps
     (exact value/policy equivalence, iterations, policy-convergence iteration,
     Bellman Q-backups, runtime).
  2. Compares MDP Optimal Policy pi* vs. Deterministic A* Replanner vs.
     Greedy Manhattan Baseline across 2,000 seeded Monte Carlo flights +
     exact Bellman Policy Evaluation V^pi(s_0).
  3. Runs Wind Intensity sensitivity sweep (wind_scale in [0.0 .. 1.5]) and
     Living Reward phase-transition sweep (r_living in [-0.2 .. -18.0]).
  4. Exports a completely transparent step-by-step Bellman walkthrough
     (single-step and converged Q(s, a) -> V*(s)) matching program output.

Outputs saved to ./results/:
  - experiment_summary.json
  - transparent_example.json
  - algorithm_comparison.csv
  - policy_comparison.csv
"""

import csv
import json
import os
from typing import Dict, List

from uav_mdp import (
    PRESET_MAPS,
    MDPConfig,
    UrbanUAVMDP,
    bellman_walkthrough,
    build_astar_policy,
    build_greedy_policy,
    evaluate_policies,
    get_map,
    policy_iteration,
    value_iteration,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def format_coord(c) -> str:
    return f"({c[0]},{c[1]})"


def verify_vi_pi_equivalence(vi_res: Dict, pi_res: Dict, states: List) -> float:
    max_val_diff = max(abs(vi_res["values"][s] - pi_res["values"][s]) for s in states)
    pol_diffs = sum(
        1 for s in vi_res["policy"] if vi_res["policy"][s] != pi_res["policy"][s]
    )
    if max_val_diff > 1e-4 or pol_diffs > 0:
        raise AssertionError(
            f"VI/PI mismatch! max_val_diff={max_val_diff:.6e}, pol_diffs={pol_diffs}"
        )
    return max_val_diff


def run_all_experiments(episodes: int = 2000, seed: int = 4801) -> Dict[str, object]:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    default_cfg = MDPConfig()

    map_summaries: Dict[str, object] = {}
    algo_rows: List[Dict[str, object]] = []
    policy_rows: List[Dict[str, object]] = []

    print("=" * 78)
    print("URBAN UAV DELIVERY MDP PLANNER - REPRODUCIBLE EXPERIMENT SUITE (CPS 4801)")
    print("=" * 78)
    print(
        f"Default MDP Config: gamma={default_cfg.gamma}, "
        f"living_reward={default_cfg.living_reward}, "
        f"goal={default_cfg.goal_reward}, hazard={default_cfg.hazard_reward}, "
        f"calm_noise={default_cfg.calm_noise}, wind_noise={default_cfg.wind_noise}"
    )
    print()

    for map_id, gmap in PRESET_MAPS.items():
        mdp = UrbanUAVMDP(gmap, default_cfg)
        vi_res = value_iteration(mdp, record_history=True)
        pi_lin_res = policy_iteration(mdp, eval_method="linear")
        pi_iter_res = policy_iteration(mdp, warm_start=True, eval_method="iterative")
        max_diff = verify_vi_pi_equivalence(vi_res, pi_lin_res, mdp.states)
        verify_vi_pi_equivalence(vi_res, pi_iter_res, mdp.states)

        astar_pol = build_astar_policy(gmap)
        greedy_pol = build_greedy_policy(gmap)

        policies = {
            "MDP Optimal (pi*)": vi_res["policy"],
            "Deterministic A*": astar_pol,
            "Greedy Manhattan": greedy_pol,
        }
        eval_res = evaluate_policies(mdp, policies, episodes=episodes, seed=seed)

        algo_rows.append({
            "map_id": map_id,
            "map_name": gmap.name,
            "flyable_states": len(mdp.non_terminal_states),
            "vi_iterations": vi_res["iterations"],
            "vi_policy_converged_iter": vi_res["policy_converged_iter"],
            "vi_q_backups": vi_res["total_q_backups"],
            "vi_runtime_ms": round(vi_res["runtime_ms"], 3),
            "pi_outer_iterations": pi_lin_res["outer_iterations"],
            "pi_linear_runtime_ms": round(pi_lin_res["runtime_ms"], 3),
            "pi_linear_q_backups": pi_lin_res["total_q_backups"],
            "pi_iter_eval_sweeps": pi_iter_res["total_eval_sweeps"],
            "pi_iter_runtime_ms": round(pi_iter_res["runtime_ms"], 3),
            "max_vi_pi_diff": round(max_diff, 8),
        })

        for pname, stats in eval_res.items():
            policy_rows.append({
                "map_id": map_id,
                "map_name": gmap.name,
                "policy": pname,
                "delivery_rate_pct": round(stats["delivery_rate"] * 100.0, 2),
                "crash_rate_pct": round(stats["crash_rate"] * 100.0, 2),
                "timeout_rate_pct": round(stats["timeout_rate"] * 100.0, 2),
                "avg_steps_delivered": (
                    round(stats["avg_steps_delivered"], 2)
                    if stats["avg_steps_delivered"] is not None
                    else None
                ),
                "mean_discounted_return": round(stats["mean_discounted_return"], 3),
                "se_discounted_return": round(stats["se_discounted_return"], 3),
                "exact_v_start": round(stats["exact_v_start"], 3),
            })

        map_summaries[map_id] = {
            "map": gmap.to_dict(),
            "flyable_states": len(mdp.non_terminal_states),
            "vi": {
                "iterations": vi_res["iterations"],
                "policy_converged_iter": vi_res["policy_converged_iter"],
                "total_q_backups": vi_res["total_q_backups"],
                "runtime_ms": round(vi_res["runtime_ms"], 4),
                "deltas": [round(d, 8) for d in vi_res["deltas"]],
                "policy_changes": vi_res["policy_changes"],
                "v_start": round(vi_res["values"][gmap.start], 6),
                "values": {format_coord(k): round(v, 6) for k, v in vi_res["values"].items()},
                "policy": {format_coord(k): v for k, v in vi_res["policy"].items()},
            },
            "pi_linear": {
                "outer_iterations": pi_lin_res["outer_iterations"],
                "policy_changes": pi_lin_res["policy_changes"],
                "total_q_backups": pi_lin_res["total_q_backups"],
                "runtime_ms": round(pi_lin_res["runtime_ms"], 4),
                "v_start": round(pi_lin_res["values"][gmap.start], 6),
            },
            "pi_iterative": {
                "outer_iterations": pi_iter_res["outer_iterations"],
                "total_eval_sweeps": pi_iter_res["total_eval_sweeps"],
                "eval_sweeps_per_iter": pi_iter_res["eval_sweeps_per_iter"],
                "policy_changes": pi_iter_res["policy_changes"],
                "total_q_backups": pi_iter_res["total_q_backups"],
                "runtime_ms": round(pi_iter_res["runtime_ms"], 4),
                "v_start": round(pi_iter_res["values"][gmap.start], 6),
            },
            "max_vi_pi_diff": round(max_diff, 8),
            "policy_evaluation": eval_res,
        }

        print(f"--- Map: {gmap.name} ({map_id}) | Flyable states: {len(mdp.non_terminal_states)} ---")
        print(
            f"  Value Iteration      : {vi_res['iterations']} iters "
            f"(policy converged at iter {vi_res['policy_converged_iter']}), "
            f"{vi_res['total_q_backups']} Q-backups, {vi_res['runtime_ms']:.2f} ms"
        )
        print(
            f"  Policy Iter (Linear) : {pi_lin_res['outer_iterations']} outer iters, "
            f"{pi_lin_res['total_q_backups']} Q-backups, {pi_lin_res['runtime_ms']:.2f} ms "
            f"[max |V_VI - V_PI| = {max_diff:.2e}]"
        )
        print(
            f"  Policy Iter (IterEv) : {pi_iter_res['outer_iterations']} outer iters "
            f"({pi_iter_res['total_eval_sweeps']} eval sweeps), {pi_iter_res['runtime_ms']:.2f} ms"
        )
        for pname, st in eval_res.items():
            steps_str = f"{st['avg_steps_delivered']:.2f}" if st["avg_steps_delivered"] else "N/A"
            print(
                f"  {pname:18s} | Deliver: {st['delivery_rate']*100:6.2f}% | "
                f"Crash: {st['crash_rate']*100:6.2f}% | "
                f"Avg Steps: {steps_str:>6s} | "
                f"MC Return: {st['mean_discounted_return']:7.2f} +/- {st['se_discounted_return']:.2f} | "
                f"Exact V(s0): {st['exact_v_start']:7.2f}"
            )
        print()

    # -------------------------------------------------------------------------
    # Sensitivity Sweeps on Showcase Map (downtown_canyon)
    # -------------------------------------------------------------------------
    showcase_map = get_map("downtown_canyon")
    astar_showcase = build_astar_policy(showcase_map)
    greedy_showcase = build_greedy_policy(showcase_map)

    def classify_downtown_route(pol: Dict) -> str:
        # Trace the intended (no-slip) route from Start (5,1)
        cur = showcase_map.start
        seen = set()
        deltas = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
        for _ in range(40):
            if cur in seen or showcase_map.is_terminal(cur):
                break
            seen.add(cur)
            if showcase_map.cell_type(cur[0], cur[1]) == "W":
                return "Wind Canyon Shortcut"
            a = pol[cur]
            dr, dc = deltas[a]
            nr, nc = cur[0] + dr, cur[1] + dc
            cur = (nr, nc) if showcase_map.is_passable(nr, nc) else cur
        return "Safe Riverfront Corridor"

    wind_scales = [0.0, 0.15, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    wind_sweep = []
    print("--- Wind Intensity Sensitivity Sweep (Downtown Wind Canyon) ---")
    for ws in wind_scales:
        cfg = MDPConfig(wind_scale=ws)
        mdp = UrbanUAVMDP(showcase_map, cfg)
        vi_res = value_iteration(mdp, record_history=False)
        ev = evaluate_policies(
            mdp,
            {
                "MDP Optimal": vi_res["policy"],
                "Deterministic A*": astar_showcase,
                "Greedy Manhattan": greedy_showcase,
            },
            episodes=episodes,
            seed=seed,
        )
        junction_action = vi_res["policy"][(3, 1)]
        route_choice = classify_downtown_route(vi_res["policy"])
        wind_sweep.append({
            "wind_scale": ws,
            "wind_canyon_noise": round(cfg.local_noise("W"), 4),
            "calm_noise": round(cfg.local_noise("."), 4),
            "junction_3_1_action": junction_action,
            "route_choice": route_choice,
            "mdp_delivery_rate": round(ev["MDP Optimal"]["delivery_rate"] * 100.0, 2),
            "mdp_crash_rate": round(ev["MDP Optimal"]["crash_rate"] * 100.0, 2),
            "mdp_exact_v0": round(ev["MDP Optimal"]["exact_v_start"], 3),
            "astar_delivery_rate": round(ev["Deterministic A*"]["delivery_rate"] * 100.0, 2),
            "astar_crash_rate": round(ev["Deterministic A*"]["crash_rate"] * 100.0, 2),
            "astar_exact_v0": round(ev["Deterministic A*"]["exact_v_start"], 3),
            "greedy_delivery_rate": round(ev["Greedy Manhattan"]["delivery_rate"] * 100.0, 2),
            "greedy_exact_v0": round(ev["Greedy Manhattan"]["exact_v_start"], 3),
        })
        print(
            f"  wind_scale={ws:4.2f} (canyon noise={cfg.local_noise('W'):.2f}) | "
            f"pi*(3,1)={junction_action} ({route_choice:24s}) | "
            f"MDP V(s0)={ev['MDP Optimal']['exact_v_start']:6.2f} ({ev['MDP Optimal']['delivery_rate']*100:5.1f}% deliv) vs "
            f"A* V(s0)={ev['Deterministic A*']['exact_v_start']:6.2f} ({ev['Deterministic A*']['delivery_rate']*100:5.1f}% deliv)"
        )
    print()

    living_rewards = [-0.2, -0.5, -1.0, -2.0, -4.0, -8.0, -12.0, -16.0, -20.0, -25.0]
    living_sweep = []
    print("--- Living Reward (Battery Drain) Phase-Transition Sweep (Downtown Wind Canyon) ---")
    for lr in living_rewards:
        cfg = MDPConfig(living_reward=lr)
        mdp = UrbanUAVMDP(showcase_map, cfg)
        vi_res = value_iteration(mdp, record_history=False)
        ev = evaluate_policies(
            mdp,
            {"MDP Optimal": vi_res["policy"], "Deterministic A*": astar_showcase},
            episodes=episodes,
            seed=seed,
        )
        junction_action = vi_res["policy"][(3, 1)]
        route_choice = classify_downtown_route(vi_res["policy"])
        living_sweep.append({
            "living_reward": lr,
            "junction_3_1_action": junction_action,
            "route_choice": route_choice,
            "mdp_delivery_rate": round(ev["MDP Optimal"]["delivery_rate"] * 100.0, 2),
            "mdp_crash_rate": round(ev["MDP Optimal"]["crash_rate"] * 100.0, 2),
            "mdp_exact_v0": round(ev["MDP Optimal"]["exact_v_start"], 3),
            "astar_exact_v0": round(ev["Deterministic A*"]["exact_v_start"], 3),
        })
        print(
            f"  r_living={lr:5.1f} | pi*(3,1)={junction_action} ({route_choice:24s}) | "
            f"MDP V(s0)={ev['MDP Optimal']['exact_v_start']:7.2f} (Crash {ev['MDP Optimal']['crash_rate']*100:5.1f}%) | "
            f"A* V(s0)={ev['Deterministic A*']['exact_v_start']:7.2f}"
        )
    print()

    # -------------------------------------------------------------------------
    # Transparent Worked Examples (Requirement #4)
    # -------------------------------------------------------------------------
    showcase_mdp = UrbanUAVMDP(showcase_map, default_cfg)
    showcase_vi = value_iteration(showcase_mdp, record_history=True)
    wt_canyon = bellman_walkthrough(showcase_mdp, showcase_vi["values"], (3, 4))
    wt_junction = bellman_walkthrough(showcase_mdp, showcase_vi["values"], (3, 1))
    # Also include an early-iteration (k=4 -> k=5) Bellman update at (3,4) and (2,7)
    wt_near_goal_k1 = bellman_walkthrough(showcase_mdp, showcase_vi["history_V"][0], (2, 7))
    wt_near_goal_k2 = bellman_walkthrough(showcase_mdp, showcase_vi["history_V"][1], (2, 7))

    transparent_pack = {
        "map_id": "downtown_canyon",
        "config": default_cfg.to_dict(),
        "canyon_exposed_cell_3_4": wt_canyon,
        "decision_junction_cell_3_1": wt_junction,
        "early_update_k0_to_k1_cell_2_7": wt_near_goal_k1,
        "early_update_k1_to_k2_cell_2_7": wt_near_goal_k2,
    }

    print("=" * 78)
    print("TRANSPARENT EXAMPLE: CONVERGED BELLMAN BACKUP AT WIND CANYON CELL (3, 4)")
    print("=" * 78)
    _print_walkthrough(wt_canyon)
    print()
    print("=" * 78)
    print("TRANSPARENT EXAMPLE: DECISION JUNCTION (3, 1) [MDP='N' vs A*='E']")
    print("=" * 78)
    _print_walkthrough(wt_junction)

    # Save all outputs
    summary = {
        "config": default_cfg.to_dict(),
        "episodes": episodes,
        "seed": seed,
        "maps": map_summaries,
        "wind_sweep": wind_sweep,
        "living_reward_sweep": living_sweep,
    }

    with open(os.path.join(RESULTS_DIR, "experiment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "transparent_example.json"), "w", encoding="utf-8") as f:
        json.dump(transparent_pack, f, indent=2)

    with open(os.path.join(RESULTS_DIR, "algorithm_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(algo_rows[0].keys()))
        writer.writeheader()
        writer.writerows(algo_rows)

    with open(os.path.join(RESULTS_DIR, "policy_comparison.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(policy_rows[0].keys()))
        writer.writeheader()
        writer.writerows(policy_rows)

    print(f"\nSaved JSON and CSV results to: {RESULTS_DIR}")
    return summary


def _print_walkthrough(wt: Dict[str, object]) -> None:
    print(
        f"State s = {tuple(wt['state'])} | Cell Type = '{wt['cell_type']}' | "
        f"Local Wind Noise = {wt['local_noise']:.2f} | gamma = {wt['gamma']}"
    )
    for act in wt["actions"]:
        star = "  <-- OPTIMAL pi*(s)" if act["action"] == wt["best_action"] else ""
        print(f"  Action {act['action']} ({act['action_name']:5s}): Q*(s, {act['action']}) = {act['q_value']:8.4f}{star}")
        for t in act["terms"]:
            note = " [BOUNCE]" if t["bounced"] else f" [type='{t['next_cell_type']}']"
            print(
                f"      s'={tuple(t['next_state'])}{note:12s} | "
                f"T={t['prob']:.2f} * (R={t['reward']:6.1f} + {wt['gamma']:.2f} * V(s')={t['v_next']:8.4f}) "
                f"= {t['contribution']:8.4f}"
            )
    print(f"  => V*(s) = max_a Q*(s, a) = {wt['v_star']:.4f}, pi*(s) = {wt['best_action']} ({wt['best_action_name']})")


if __name__ == "__main__":
    run_all_experiments()
