"""
Core Markov Decision Process (MDP) engine for Urban UAV Delivery.

Matches CPS 4801 Lecture 5 & Lecture 6 formalisms exactly:
  - Bellman Optimality Equation:
        V*(s) = max_a Q*(s, a)
        Q*(s, a) = sum_{s'} T(s, a, s') [ R(s, a, s') + gamma * V*(s') ]
  - Value Iteration (synchronous Bellman backups, O(S^2 A) per sweep)
  - Policy Evaluation (iterative fixed-policy Bellman updates, O(S^2) per sweep)
  - Policy Extraction (one-step lookahead argmax)
  - Policy Iteration (alternating evaluation & improvement until policy convergence)
"""

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple

from .maps import Coord, GridMap

ACTIONS: Tuple[str, ...] = ("N", "E", "S", "W")

ACTION_NAMES: Dict[str, str] = {
    "N": "North",
    "E": "East",
    "S": "South",
    "W": "West",
}

ACTION_DELTAS: Dict[str, Tuple[int, int]] = {
    "N": (-1, 0),
    "E": (0, 1),
    "S": (1, 0),
    "W": (0, -1),
}

# 90-degree counter-clockwise (left) and clockwise (right) perpendicular drift actions
PERPENDICULAR_ACTIONS: Dict[str, Tuple[str, str]] = {
    "N": ("W", "E"),
    "E": ("N", "S"),
    "S": ("E", "W"),
    "W": ("S", "N"),
}


@dataclass(frozen=True)
class MDPConfig:
    gamma: float = 0.95
    living_reward: float = -1.0
    goal_reward: float = 100.0
    hazard_reward: float = -100.0
    calm_noise: float = 0.10       # Total perpendicular slip probability on calm tiles
    wind_noise: float = 0.40       # Total perpendicular slip probability in wind canyons
    wind_scale: float = 1.0        # Global wind multiplier for sensitivity / demo slider
    theta: float = 1e-6            # Convergence tolerance
    max_iterations: int = 500

    def local_noise(self, cell_type: str) -> float:
        base = self.wind_noise if cell_type == "W" else self.calm_noise
        return max(0.0, min(0.80, base * self.wind_scale))

    def to_dict(self) -> Dict[str, float]:
        return {
            "gamma": self.gamma,
            "living_reward": self.living_reward,
            "goal_reward": self.goal_reward,
            "hazard_reward": self.hazard_reward,
            "calm_noise": self.calm_noise,
            "wind_noise": self.wind_noise,
            "wind_scale": self.wind_scale,
            "theta": self.theta,
            "max_iterations": self.max_iterations,
        }


class UrbanUAVMDP:
    """Discrete finite MDP representing urban UAV airspace dynamics."""

    def __init__(self, grid_map: GridMap, config: Optional[MDPConfig] = None):
        self.grid_map = grid_map
        self.config = config or MDPConfig()

        # Enumerate all flyable states (excluding impassable buildings 'B')
        self.states: List[Coord] = []
        self.non_terminal_states: List[Coord] = []
        self.terminal_states: List[Coord] = []

        for r in range(grid_map.rows):
            for c in range(grid_map.cols):
                if grid_map.is_passable(r, c):
                    s = (r, c)
                    self.states.append(s)
                    if grid_map.is_terminal(s):
                        self.terminal_states.append(s)
                    else:
                        self.non_terminal_states.append(s)

        # Precompute transition table T(s, a) -> List[(s_next, prob, reward)]
        self._transitions: Dict[Tuple[Coord, str], List[Tuple[Coord, float, float]]] = {}
        for s in self.non_terminal_states:
            for a in ACTIONS:
                self._transitions[(s, a)] = self._compute_transitions(s, a)

    def _step_from(self, state: Coord, action: str) -> Coord:
        dr, dc = ACTION_DELTAS[action]
        nr, nc = state[0] + dr, state[1] + dc
        if self.grid_map.is_passable(nr, nc):
            return (nr, nc)
        # Wall or skyscraper bounce: UAV remains in current cell
        return state

    def reward(self, state: Coord, action: str, next_state: Coord) -> float:
        ct = self.grid_map.cell_type(next_state[0], next_state[1])
        if ct == "G":
            return self.config.goal_reward
        if ct == "X":
            return self.config.hazard_reward
        return self.config.living_reward

    def _compute_transitions(self, state: Coord, action: str) -> List[Tuple[Coord, float, float]]:
        cell_type = self.grid_map.cell_type(state[0], state[1])
        noise = self.config.local_noise(cell_type)
        p_intended = 1.0 - noise
        p_left = noise / 2.0
        p_right = noise / 2.0
        a_left, a_right = PERPENDICULAR_ACTIONS[action]

        raw_outcomes = [
            (self._step_from(state, action), p_intended),
            (self._step_from(state, a_left), p_left),
            (self._step_from(state, a_right), p_right),
        ]

        # Aggregate probabilities when multiple drift directions bounce to the same cell
        merged: Dict[Coord, float] = {}
        for ns, prob in raw_outcomes:
            if prob > 0.0:
                merged[ns] = merged.get(ns, 0.0) + prob

        return [(ns, prob, self.reward(state, action, ns)) for ns, prob in merged.items()]

    def transitions(self, state: Coord, action: str) -> List[Tuple[Coord, float, float]]:
        """Return list of (next_state, probability, reward) tuples for (s, a)."""
        if self.grid_map.is_terminal(state):
            return []
        return self._transitions[(state, action)]

    def q_value(self, values: Dict[Coord, float], state: Coord, action: str) -> float:
        """Compute one-step Bellman lookahead Q(s, a) given state value table V."""
        if self.grid_map.is_terminal(state):
            return 0.0
        gamma = self.config.gamma
        total = 0.0
        for ns, prob, rew in self.transitions(state, action):
            total += prob * (rew + gamma * values[ns])
        return total


def compute_q_table(
    mdp: UrbanUAVMDP, values: Dict[Coord, float]
) -> Dict[Coord, Dict[str, float]]:
    """Compute Q(s, a) for every non-terminal state s and every action a."""
    q_table: Dict[Coord, Dict[str, float]] = {}
    for s in mdp.non_terminal_states:
        q_table[s] = {a: mdp.q_value(values, s, a) for a in ACTIONS}
    return q_table


def extract_policy(
    mdp: UrbanUAVMDP, values: Dict[Coord, float], tie_tol: float = 1e-12
) -> Dict[Coord, str]:
    """Policy extraction: pi(s) = argmax_a Q(s, a) with deterministic tie-breaking (N, E, S, W)."""
    policy: Dict[Coord, str] = {}
    for s in mdp.non_terminal_states:
        best_action = ACTIONS[0]
        best_q = mdp.q_value(values, s, best_action)
        for a in ACTIONS[1:]:
            q = mdp.q_value(values, s, a)
            if q > best_q + tie_tol:
                best_q = q
                best_action = a
        policy[s] = best_action
    return policy


def value_iteration(
    mdp: UrbanUAVMDP, record_history: bool = True
) -> Dict[str, object]:
    """
    Synchronous Value Iteration (CPS 4801 Lecture 5 & 6).
    Tracks both value convergence and the earlier policy convergence iteration.
    """
    t0 = time.perf_counter()
    V: Dict[Coord, float] = {s: 0.0 for s in mdp.states}
    prev_policy: Optional[Dict[Coord, str]] = None

    deltas: List[float] = []
    policy_changes: List[int] = []
    history_V: List[Dict[Coord, float]] = [dict(V)] if record_history else []
    history_policy: List[Dict[Coord, str]] = []

    total_backups = 0
    iterations = 0

    for k in range(1, mdp.config.max_iterations + 1):
        V_next: Dict[Coord, float] = {s: 0.0 for s in mdp.states}
        cur_policy: Dict[Coord, str] = {}
        max_delta = 0.0

        for s in mdp.non_terminal_states:
            best_action = ACTIONS[0]
            best_q = mdp.q_value(V, s, best_action)
            for a in ACTIONS[1:]:
                q = mdp.q_value(V, s, a)
                if q > best_q + 1e-12:
                    best_q = q
                    best_action = a
            total_backups += len(ACTIONS)  # One Q-backup per action
            V_next[s] = best_q
            cur_policy[s] = best_action
            diff = abs(V_next[s] - V[s])
            if diff > max_delta:
                max_delta = diff

        changed = (
            len(mdp.non_terminal_states)
            if prev_policy is None
            else sum(1 for s in mdp.non_terminal_states if cur_policy[s] != prev_policy[s])
        )
        V = V_next
        prev_policy = cur_policy
        iterations = k
        deltas.append(max_delta)
        policy_changes.append(changed)

        if record_history:
            history_V.append(dict(V))
            history_policy.append(dict(cur_policy))

        if max_delta < mdp.config.theta:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_policy = extract_policy(mdp, V)
    q_table = compute_q_table(mdp, V)

    # Determine the exact iteration where the policy permanently matched pi*
    policy_converged_iter = iterations
    if record_history and history_policy:
        for idx, pol in enumerate(history_policy, start=1):
            if all(pol[s] == final_policy[s] for s in mdp.non_terminal_states):
                policy_converged_iter = idx
                break

    return {
        "algorithm": "Value Iteration",
        "values": V,
        "q_values": q_table,
        "policy": final_policy,
        "iterations": iterations,
        "policy_converged_iter": policy_converged_iter,
        "total_q_backups": total_backups,
        "final_delta": deltas[-1] if deltas else 0.0,
        "deltas": deltas,
        "policy_changes": policy_changes,
        "runtime_ms": elapsed_ms,
        "history_V": history_V,
        "history_policy": history_policy,
    }


def policy_evaluation(
    mdp: UrbanUAVMDP,
    policy: Dict[Coord, str],
    init_values: Optional[Dict[Coord, float]] = None,
    theta: Optional[float] = None,
    max_sweeps: int = 500,
) -> Tuple[Dict[Coord, float], int, int]:
    """
    Iterative Policy Evaluation for a fixed policy pi (CPS 4801 Lecture 6):
        V_{k+1}^pi(s) <- sum_{s'} T(s, pi(s), s') [ R(s, pi(s), s') + gamma * V_k^pi(s') ]
    Complexity per sweep: O(S^2) (1 action per state instead of |A|).
    """
    tol = mdp.config.theta if theta is None else theta
    V: Dict[Coord, float] = (
        dict(init_values) if init_values is not None else {s: 0.0 for s in mdp.states}
    )
    sweeps = 0
    q_backups = 0

    for _ in range(max_sweeps):
        V_next = {s: 0.0 for s in mdp.states}
        max_delta = 0.0
        for s in mdp.non_terminal_states:
            a = policy[s]
            val = mdp.q_value(V, s, a)
            q_backups += 1
            V_next[s] = val
            diff = abs(val - V[s])
            if diff > max_delta:
                max_delta = diff
        V = V_next
        sweeps += 1
        if max_delta < tol:
            break

    return V, sweeps, q_backups


def _solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    """Pure-Python Gaussian elimination with partial pivoting for small/medium MDPs."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]

    for col in range(n):
        # Partial pivoting for numerical stability
        pivot_row = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot_row][col]) < 1e-15:
            raise ValueError("Singular matrix in exact linear policy evaluation")
        if pivot_row != col:
            M[col], M[pivot_row] = M[pivot_row], M[col]

        pivot_val = M[col][col]
        for r in range(col + 1, n):
            factor = M[r][col] / pivot_val
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                M[r][c] -= factor * M[col][c]

    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def policy_evaluation_linear(
    mdp: UrbanUAVMDP, policy: Dict[Coord, str]
) -> Dict[Coord, float]:
    """
    Exact Policy Evaluation via Linear System Solver (CPS 4801 Lecture 6, Slide 18):
    Solves (I - gamma * P^pi) V^pi = R^pi directly in pure Python.
    """
    states = mdp.non_terminal_states
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    gamma = mdp.config.gamma

    A = [[0.0] * n for _ in range(n)]
    b = [0.0] * n

    for i, s in enumerate(states):
        A[i][i] = 1.0
        a = policy[s]
        for ns, prob, rew in mdp.transitions(s, a):
            b[i] += prob * rew
            if ns in idx:
                A[i][idx[ns]] -= gamma * prob

    sol = _solve_linear_system(A, b)
    V: Dict[Coord, float] = {s: 0.0 for s in mdp.states}
    for i, s in enumerate(states):
        V[s] = sol[i]
    return V


def policy_iteration(
    mdp: UrbanUAVMDP,
    warm_start: bool = True,
    eval_method: str = "linear",
) -> Dict[str, object]:
    """
    Policy Iteration (CPS 4801 Lecture 6):
      1. Initialize arbitrary policy pi_0 (all 'N').
      2. Policy Evaluation: compute V^{pi_i} via exact linear solver (Lecture 6 Slide 18)
         or iterative Bellman updates.
      3. Policy Improvement: pi_{i+1}(s) = argmax_a Q^{pi_i}(s, a).
      4. Repeat until policy is stable.
    """
    t0 = time.perf_counter()
    policy: Dict[Coord, str] = {s: "N" for s in mdp.non_terminal_states}
    V: Dict[Coord, float] = {s: 0.0 for s in mdp.states}

    outer_iters = 0
    total_eval_sweeps = 0
    total_q_backups = 0
    eval_sweeps_per_iter: List[int] = []
    policy_changes_per_iter: List[int] = []
    history_V: List[Dict[Coord, float]] = []
    history_policy: List[Dict[Coord, str]] = []

    for i in range(1, mdp.config.max_iterations + 1):
        outer_iters = i
        # Step 1: Policy Evaluation
        if eval_method == "linear":
            V = policy_evaluation_linear(mdp, policy)
            sweeps = 1
            eval_backups = len(mdp.non_terminal_states)
        else:
            V, sweeps, eval_backups = policy_evaluation(
                mdp, policy, init_values=V if warm_start else None
            )
        total_eval_sweeps += sweeps
        total_q_backups += eval_backups
        eval_sweeps_per_iter.append(sweeps)

        # Step 2: Policy Improvement (one-step lookahead, O(S^2 A))
        new_policy = extract_policy(mdp, V)
        total_q_backups += len(mdp.non_terminal_states) * len(ACTIONS)
        changed = sum(
            1 for s in mdp.non_terminal_states if new_policy[s] != policy[s]
        )
        policy_changes_per_iter.append(changed)
        history_V.append(dict(V))
        history_policy.append(dict(new_policy))

        policy = new_policy
        if changed == 0:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    q_table = compute_q_table(mdp, V)

    return {
        "algorithm": f"Policy Iteration ({eval_method})",
        "eval_method": eval_method,
        "values": V,
        "q_values": q_table,
        "policy": policy,
        "outer_iterations": outer_iters,
        "total_eval_sweeps": total_eval_sweeps,
        "eval_sweeps_per_iter": eval_sweeps_per_iter,
        "policy_changes": policy_changes_per_iter,
        "total_q_backups": total_q_backups,
        "runtime_ms": elapsed_ms,
        "history_V": history_V,
        "history_policy": history_policy,
    }


def bellman_walkthrough(
    mdp: UrbanUAVMDP,
    values: Dict[Coord, float],
    state: Coord,
) -> Dict[str, object]:
    """
    Generate a completely transparent, term-by-term Bellman calculation
    for a single state s so every intermediate quantity matches program output.
    """
    cell_type = mdp.grid_map.cell_type(state[0], state[1])
    noise = mdp.config.local_noise(cell_type)
    gamma = mdp.config.gamma

    action_details = []
    best_action = None
    best_q = float("-inf")

    for a in ACTIONS:
        terms = []
        q_sum = 0.0
        for ns, prob, rew in mdp.transitions(state, a):
            v_ns = values[ns]
            contrib = prob * (rew + gamma * v_ns)
            q_sum += contrib
            terms.append({
                "next_state": list(ns),
                "next_cell_type": mdp.grid_map.cell_type(ns[0], ns[1]),
                "bounced": ns == state,
                "prob": round(prob, 6),
                "reward": round(rew, 6),
                "v_next": round(v_ns, 6),
                "discounted_future": round(gamma * v_ns, 6),
                "term_value": round(rew + gamma * v_ns, 6),
                "contribution": round(contrib, 6),
            })
        action_details.append({
            "action": a,
            "action_name": ACTION_NAMES[a],
            "q_value": round(q_sum, 6),
            "terms": terms,
        })
        if q_sum > best_q + 1e-12:
            best_q = q_sum
            best_action = a

    return {
        "state": list(state),
        "cell_type": cell_type,
        "local_noise": round(noise, 6),
        "gamma": gamma,
        "living_reward": mdp.config.living_reward,
        "best_action": best_action,
        "best_action_name": ACTION_NAMES[best_action] if best_action else None,
        "v_star": round(best_q, 6),
        "actions": action_details,
    }
