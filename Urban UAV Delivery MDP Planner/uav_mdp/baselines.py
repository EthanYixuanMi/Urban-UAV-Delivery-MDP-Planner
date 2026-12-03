"""
Baseline planners for quantitative comparison against the MDP optimal policy:
  1. Deterministic A* Replanner (CPS 4801 Lecture 3):
     Plans the shortest obstacle- and hazard-free path using A* with admissible
     Manhattan distance heuristic h(n), ignoring wind stochasticity.
     Computed for every flyable non-terminal state so even if crosswind pushes
     the UAV off course, it immediately replans the shortest deterministic path.
  2. Greedy Manhattan Baseline (CPS 4801 Lecture 2/3 Reflex/Greedy):
     Picks the passable non-hazard neighbor minimizing Manhattan distance to goal.
"""

import heapq
from typing import Dict, List, Optional, Tuple

from .maps import Coord, GridMap
from .mdp import ACTIONS, ACTION_DELTAS


def _manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _min_goal_manhattan(state: Coord, goals: Tuple[Coord, ...]) -> int:
    return min(_manhattan(state, g) for g in goals)


def astar_shortest_path(
    grid_map: GridMap, start: Coord, avoid_hazards: bool = True
) -> Tuple[Optional[List[Coord]], Optional[List[str]], int]:
    """
    A* Graph Search with admissible Manhattan distance heuristic.
    Returns (path_states, path_actions, nodes_expanded).
    """
    if grid_map.is_terminal(start):
        return [start], [], 0

    goals = set(grid_map.goals)
    # Priority queue entries: (f, g, tie_idx, state)
    counter = 0
    start_h = _min_goal_manhattan(start, grid_map.goals)
    fringe: List[Tuple[int, int, int, Coord]] = [(start_h, 0, counter, start)]
    came_from: Dict[Coord, Tuple[Optional[Coord], Optional[str]]] = {start: (None, None)}
    best_g: Dict[Coord, int] = {start: 0}
    closed = set()
    expanded = 0

    while fringe:
        f_val, g_val, _, cur = heapq.heappop(fringe)
        if cur in closed:
            continue
        closed.add(cur)

        # Goal test on dequeue (Lecture 3 optimality requirement!)
        if cur in goals:
            states: List[Coord] = []
            actions: List[str] = []
            node: Optional[Coord] = cur
            while node is not None:
                states.append(node)
                prev, act = came_from[node]
                if act is not None:
                    actions.append(act)
                node = prev
            states.reverse()
            actions.reverse()
            return states, actions, expanded

        expanded += 1
        for a in ACTIONS:
            dr, dc = ACTION_DELTAS[a]
            nr, nc = cur[0] + dr, cur[1] + dc
            if not grid_map.is_passable(nr, nc):
                continue
            nxt = (nr, nc)
            if avoid_hazards and grid_map.cell_type(nr, nc) == "X":
                continue
            ng = g_val + 1
            if ng < best_g.get(nxt, 10**9):
                best_g[nxt] = ng
                came_from[nxt] = (cur, a)
                counter += 1
                nf = ng + _min_goal_manhattan(nxt, grid_map.goals)
                heapq.heappush(fringe, (nf, ng, counter, nxt))

    return None, None, expanded


def build_astar_policy(grid_map: GridMap) -> Dict[Coord, str]:
    """
    Deterministic A* Replanning policy:
    At every non-terminal state, selects the first action along the A* shortest
    deterministic path avoiding buildings and hazards (ignores stochastic wind drift).
    """
    policy: Dict[Coord, str] = {}
    for r in range(grid_map.rows):
        for c in range(grid_map.cols):
            s = (r, c)
            if not grid_map.is_passable(r, c) or grid_map.is_terminal(s):
                continue
            _, actions, _ = astar_shortest_path(grid_map, s, avoid_hazards=True)
            if actions:
                policy[s] = actions[0]
            else:
                # Fallback if completely surrounded by hazards
                _, actions_any, _ = astar_shortest_path(grid_map, s, avoid_hazards=False)
                policy[s] = actions_any[0] if actions_any else "N"
    return policy


def build_greedy_policy(grid_map: GridMap) -> Dict[Coord, str]:
    """
    Myopic Greedy Manhattan policy (reflex baseline):
    Picks the action whose deterministic next cell minimizes Manhattan distance
    to the nearest goal without colliding into buildings or hazards.
    """
    policy: Dict[Coord, str] = {}
    for r in range(grid_map.rows):
        for c in range(grid_map.cols):
            s = (r, c)
            if not grid_map.is_passable(r, c) or grid_map.is_terminal(s):
                continue
            best_a = "N"
            best_score = float("inf")
            for a in ACTIONS:
                dr, dc = ACTION_DELTAS[a]
                nr, nc = r + dr, c + dc
                if not grid_map.is_passable(nr, nc):
                    continue
                ct = grid_map.cell_type(nr, nc)
                penalty = 1000.0 if ct == "X" else 0.0
                score = _min_goal_manhattan((nr, nc), grid_map.goals) + penalty
                if score < best_score:
                    best_score = score
                    best_a = a
            policy[s] = best_a
    return policy
