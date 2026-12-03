"""
Reproducible Monte Carlo UAV flight simulator for evaluating MDP optimal
policies against Deterministic A* and Greedy baselines under stochastic winds.
"""

import random
from typing import Dict, List, Optional, Tuple

from .maps import Coord
from .mdp import UrbanUAVMDP, policy_evaluation


def run_episode(
    mdp: UrbanUAVMDP,
    policy: Dict[Coord, str],
    rng: random.Random,
    max_steps: int = 200,
) -> Dict[str, object]:
    """Simulate a single UAV delivery flight from start until goal, crash, or timeout."""
    state: Coord = mdp.grid_map.start
    trajectory: List[Coord] = [state]
    undiscounted_return = 0.0
    discounted_return = 0.0
    discount = 1.0
    gamma = mdp.config.gamma
    outcome = "timeout"

    for step in range(1, max_steps + 1):
        if mdp.grid_map.is_terminal(state):
            break
        action = policy[state]
        transitions = mdp.transitions(state, action)

        # Sample next state from exact transition distribution T(s, a, s')
        u = rng.random()
        cum = 0.0
        chosen_ns, chosen_rew = transitions[-1][0], transitions[-1][2]
        for ns, prob, rew in transitions:
            cum += prob
            if u <= cum:
                chosen_ns, chosen_rew = ns, rew
                break

        undiscounted_return += chosen_rew
        discounted_return += discount * chosen_rew
        discount *= gamma
        state = chosen_ns
        trajectory.append(state)

        ct = mdp.grid_map.cell_type(state[0], state[1])
        if ct == "G":
            outcome = "delivered"
            break
        if ct == "X":
            outcome = "crashed"
            break

    return {
        "outcome": outcome,
        "steps": len(trajectory) - 1,
        "undiscounted_return": undiscounted_return,
        "discounted_return": discounted_return,
        "trajectory": trajectory,
    }


def simulate_policy(
    mdp: UrbanUAVMDP,
    policy: Dict[Coord, str],
    episodes: int = 2000,
    seed: int = 4801,
    max_steps: int = 200,
) -> Dict[str, object]:
    """Evaluate a policy via Monte Carlo rollouts + exact Bellman Policy Evaluation at s_0."""
    rng = random.Random(seed)
    delivered = 0
    crashed = 0
    timeouts = 0
    total_steps = 0
    delivered_steps = 0
    total_disc = 0.0
    total_undisc = 0.0
    disc_returns: List[float] = []

    for _ in range(episodes):
        ep = run_episode(mdp, policy, rng, max_steps=max_steps)
        if ep["outcome"] == "delivered":
            delivered += 1
            delivered_steps += ep["steps"]
        elif ep["outcome"] == "crashed":
            crashed += 1
        else:
            timeouts += 1
        total_steps += ep["steps"]
        total_disc += ep["discounted_return"]
        total_undisc += ep["undiscounted_return"]
        disc_returns.append(ep["discounted_return"])

    mean_disc = total_disc / episodes
    variance = sum((x - mean_disc) ** 2 for x in disc_returns) / max(1, episodes - 1)
    std_disc = variance ** 0.5
    se_disc = std_disc / (episodes ** 0.5)

    # Exact analytical expected discounted return V^pi(s_0) via Policy Evaluation
    exact_V, _, _ = policy_evaluation(mdp, policy)
    exact_start_val = exact_V[mdp.grid_map.start]

    return {
        "episodes": episodes,
        "seed": seed,
        "delivery_rate": delivered / episodes,
        "crash_rate": crashed / episodes,
        "timeout_rate": timeouts / episodes,
        "avg_steps_all": total_steps / episodes,
        "avg_steps_delivered": (delivered_steps / delivered) if delivered > 0 else None,
        "mean_discounted_return": mean_disc,
        "se_discounted_return": se_disc,
        "std_discounted_return": std_disc,
        "mean_undiscounted_return": total_undisc / episodes,
        "exact_v_start": exact_start_val,
    }


def evaluate_policies(
    mdp: UrbanUAVMDP,
    policies: Dict[str, Dict[Coord, str]],
    episodes: int = 2000,
    seed: int = 4801,
) -> Dict[str, Dict[str, object]]:
    """Run Monte Carlo + exact evaluation for a dictionary of named policies."""
    results: Dict[str, Dict[str, object]] = {}
    for name, pol in policies.items():
        results[name] = simulate_policy(mdp, pol, episodes=episodes, seed=seed)
    return results
