# Urban UAV Delivery MDP Planner (CPS 4801 Final Project)

An interactive intelligent decision-making system that models autonomous medical drone routing in windy urban airspace as a **Markov Decision Process (MDP)**, solved from scratch with **Value Iteration** and **Policy Iteration** (CPS 4801 Lectures 5 & 6) and quantitatively benchmarked against **Deterministic A\* Replanning** (Lecture 3) and **Greedy Manhattan** baselines.

---

## 1. Problem Definition & MDP Representation

- **Input**: A discrete urban airspace map ($10 \times 7$ city grid) specifying a dispatch depot (`S`), hospital helipad (`G`), tall skyscrapers (`B`), high-voltage/storm hazard zones (`X`), calm corridors (`.`), and turbulent high-rise wind canyons (`W`), along with discount factor $\gamma$, living reward (per-step battery cost) $r_{\text{living}}$, and wind turbulence intensity.
- **Expected Output**: Optimal state values $V^*(s)$, action-values $Q^*(s,a)$, and a complete optimal flight policy $\pi^*(s): S \to \{\text{N}, \text{E}, \text{S}, \text{W}\}$.
- **Success Criteria**: Maximize expected discounted utility $V^\pi(s_0)$ and delivery success rate while minimizing crash probability under stochastic crosswinds, verified across 2,000 seeded Monte Carlo rollouts and exact Bellman Policy Evaluation.
- **Formal MDP Tuple $(S, A, T, R, \gamma)$**:
  - **States $S$**: All passable (non-building) city grid cells $(r, c)$. Entering `G` or `X` terminates the episode ($V(s_{\text{term}}) = 0$).
  - **Actions $A$**: $\{\text{N}, \text{E}, \text{S}, \text{W}\}$.
  - **Transition Dynamics $T(s, a, s')$**: Action $a$ succeeds with probability $1 - \sigma(s)$ and drifts perpendicularly left or right with probability $\sigma(s)/2$ each. Default local wind noise: $\sigma(\text{Calm}) = 0.10$, $\sigma(\text{Wind Canyon}) = 0.40$. Moves into map borders or skyscrapers (`B`) bounce back to $s$.
  - **Rewards $R(s, a, s')$**: $+100$ on entering `G`, $-100$ on entering `X`, and $r_{\text{living}} = -1.0$ per non-terminal step.
  - **Bellman Optimality Equations** ($\gamma = 0.95$):
    $$Q^*(s, a) = \sum_{s'} T(s, a, s')\left[R(s, a, s') + \gamma V^*(s')\right], \qquad V^*(s) = \max_{a \in A} Q^*(s, a)$$

---

## 2. Quick Start (How to Run & Reproduce)

### A. Launch the Interactive City-Map Web Demo (Zero Dependencies / Offline)
Simply double-click or open in any modern browser (Chrome, Edge, Safari, Firefox):
```
demo/uav_mdp_demo.html
```
- **No server, no internet, no installation required.**
- Features animated urban airspace map, wind-canyon streamlines, live 20-UAV MDP vs. A\* swarm race, Value Iteration step-by-step animation, CS188-style 4-triangle $Q^*(s,a)$ view, live wind/battery/$\gamma$ sliders, interactive map editor, and clickable **Transparent Bellman Walkthrough Inspector** (verified to match Python outputs within $5 \times 10^{-7}$).

### B. Run the Reproducible Pure-Python Experiment Suite (Zero External Dependencies)
```bash
python run_experiments.py
```
Runs with Python 3 standard library only. Prints the full quantitative comparisons and transparent Bellman walkthrough, and saves reproducible outputs to `results/`:
- `results/experiment_summary.json`
- `results/transparent_example.json`
- `results/algorithm_comparison.csv`
- `results/policy_comparison.csv`

### C. Regenerate Static Figures for Slides (Optional — Pre-Generated in `results/figures/`)
Requires `matplotlib` and `numpy` (e.g., Anaconda Python):
```bash
python generate_charts.py
```
Outputs 4 high-DPI charts into `results/figures/`:
1. `fig1_map_policy_values.png` — Optimal $V^*(s)$ heatmap & $\pi^*(s)$ vs. Deterministic A\* path
2. `fig2_vi_vs_pi_convergence.png` — Value Iteration residual vs. Policy Iteration Q-backups
3. `fig3_policy_mc_comparison.png` — 2,000-flight Monte Carlo delivery rate & utility comparison
4. `fig4_wind_living_sensitivity.png` — Wind turbulence & battery-cost 3-phase policy transitions

### D. View the Presentation Slides
Open `presentation/slides.html` in any browser (`←`/`→` or `Space` to advance slides) and follow the timed 4-minute script in `presentation/presentation_script_and_outline.md`.

---

## 3. Key Quantitative Results

### Policy Comparison Across 3 Urban Airspace Maps (2,000 Seeded Flights Each, Seed = `4801`)

| Map Scenario | Policy | Delivery Rate | Crash Rate | MC Return ($\pm$ SE) | Exact $V^\pi(s_0)$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Downtown Wind Canyon** | **MDP Optimal ($\pi^*$)** | **100.00%** | **0.00%** | **+30.22 ± 0.11** | **+30.27** |
| Downtown Wind Canyon | Deterministic A\* Replanner | 41.20% | 58.80% | -24.18 ± 1.26 | -26.07 |
| Downtown Wind Canyon | Greedy Manhattan | 41.15% | 58.85% | -23.59 ± 0.86 | -23.89 |
| **Harbor Bridge Storm** | **MDP Optimal ($\pi^*$)** | **100.00%** | **0.00%** | **+39.47 ± 0.12** | **+39.38** |
| Harbor Bridge Storm | Deterministic A\* Replanner | 69.50% | 30.50% | +7.99 ± 1.21 | +9.35 |
| Harbor Bridge Storm | Greedy Manhattan | 69.70% | 30.30% | +7.57 ± 1.20 | +7.57 |
| **Midtown Skyline Maze** | **MDP Optimal ($\pi^*$)** | **99.30%** | **0.70%** | **+41.70 ± 0.28** | **+42.02** |
| Midtown Skyline Maze | Deterministic A\* Replanner | 96.70% | 3.30% | +39.32 ± 0.49 | +39.82 |
| Midtown Skyline Maze | Greedy Manhattan | 96.20% | 3.80% | +38.89 ± 0.51 | +39.70 |

### Algorithm Efficiency: Value Iteration vs. Policy Iteration (Linear Solver, Lec 6 Slide 18)

| Map Scenario | Flyable States | VI Iters (Policy Fixed @) | VI Q-Backups | PI Outer Iters | PI Q-Backups | Max $\|V_{\text{VI}} - V_{\text{PI}}\|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Downtown Wind Canyon | 44 | 104 (**Iter 18**) | 18,304 | **10** | **2,200** | $4.81 \times 10^{-6}$ |
| Harbor Bridge Storm | 53 | 39 (**Iter 14**) | 8,268 | **6** | **1,590** | $5.45 \times 10^{-7}$ |
| Midtown Skyline Maze | 54 | 70 (**Iter 11**) | 15,120 | **7** | **1,890** | $2.95 \times 10^{-6}$ |

> **Course Insight Verified**: On Downtown Wind Canyon, **82.7%** of Value Iteration sweeps (iterations 19–104) refine value decimals after the optimal policy $\pi^*$ has already stabilized at iteration 18 — confirming CPS 4801 Lecture 6's core motivation for Policy Iteration.

---

## 4. Transparent Bellman Walkthrough — Cell `(3, 4)` (Wind Canyon)

At cell $s = (3, 4)$ (`WIND`, $\sigma = 0.40$, $\gamma = 0.95$, $r_{\text{living}} = -1.0$), a skyscraper tower sits to the North `(2,4)` and high-voltage power lines sit to the South `(4,4)`:

- **Action `E` (A\*'s naive choice)**:
  $$Q^*(s, \text{E}) = 0.60(-1 + 0.95 \cdot 31.0596) + 0.20(-1 + 0.95 \cdot 23.8134) + 0.20(-100 + 0.95 \cdot 0) = 17.1040 + 4.3245 - 20.0000 = \mathbf{+1.4285}$$
- **Action `N` (MDP Optimal $\pi^*(s)$ — Emergent Wall-Bounce!)**:
  $$Q^*(s, \text{N}) = 0.60(-1 + 0.95 \cdot 23.8134) + 0.20(-1 + 0.95 \cdot 28.0970) + 0.20(-1 + 0.95 \cdot 31.0596) = 12.9736 + 5.1384 + 5.7013 = \mathbf{+23.8134}$$
- **Action `W`**: $Q^*(s, \text{W}) = \mathbf{-0.2602}$ &nbsp;|&nbsp; **Action `S`**: $Q^*(s, \text{S}) = \mathbf{-49.1602}$

Because aiming North bounces safely off the skyscraper while perpendicular gusts only move the UAV East/West (0% chance of entering `(4,4)`), the Bellman equation discovers a **zero-crash wall-bouncing maneuver** (`+23.81` vs. `+1.43`).

---

## 5. Project Structure, Original Code & External Sources

```
├── uav_mdp/
│   ├── __init__.py          # Package exports
│   ├── maps.py              # 3 urban city airspace maps & landmark metadata (original)
│   ├── mdp.py               # Pure-Python MDP, VI, PI (linear & iterative), walkthrough (original)
│   ├── baselines.py         # Pure-Python A* replanner & Greedy Manhattan baselines (original)
│   └── simulate.py          # Seeded Monte Carlo simulator & exact evaluation (original)
├── run_experiments.py       # Zero-dependency reproducible experiment runner (original)
├── generate_charts.py       # Matplotlib chart generator for figures (original)
├── demo/
│   └── uav_mdp_demo.html    # Single-file offline interactive city-map Web Demo (original)
├── presentation/
│   ├── slides.html          # Self-contained 7-slide HTML presentation deck (original)
│   └── presentation_script_and_outline.md  # Timed 4-minute script & Q&A prep (original)
├── results/                 # Generated JSON/CSV tables and PNG figures
└── README.md
```

### Authorship & External Sources / Reused Components
- **Written from scratch (100% original implementation)**:
  - All MDP solvers (`value_iteration`, `policy_iteration`, `policy_evaluation`, `policy_evaluation_linear` Gaussian elimination, `bellman_walkthrough`), deterministic `A*` and `Greedy` baselines, Monte Carlo simulator, urban airspace scenarios, HTML5 Canvas interactive city-map visualization, and JS MDP solver mirror.
- **External libraries & course references**:
  - **Python Standard Library** (`heapq`, `random`, `json`, `csv`, `time`, `dataclasses`) — core simulation and solver runtime.
  - **Matplotlib & NumPy** (optional, used only in `generate_charts.py`) — static PNG chart rendering for slides.
  - **Course Theoretical Basis**: CPS 4801 Lecture Slides (`cps4801-lec03.pdf`, `cps4801-lec05.pdf`, `cps4801-lec06.pdf`, adapted from UC Berkeley CS188 *Introduction to Artificial Intelligence* and Russell & Norvig, *Artificial Intelligence: A Modern Approach*).
  - **Mulberry32 PRNG** (standard 6-line public-domain deterministic 32-bit PRNG algorithm) used in `demo/uav_mdp_demo.html` so browser Monte Carlo runs are repeatable.

---

## 6. Known Limitations (Grounded in CPS 4801 Lectures 5 & 6)

1. **Offline Planning / Known Dynamics Assumption**: Both Value Iteration and Policy Iteration assume exact prior knowledge of $T(s, a, s')$ and $R(s, a, s')$. Real urban micro-gusts change dynamically; unknown dynamics require **online Reinforcement Learning** (e.g., Q-learning, introduced at the end of Lecture 6).
2. **State-Space Scaling**: Adding continuous velocity, altitude layers, or explicit battery-level states causes tabular dynamic programming ($O(S^2 A)$ per VI sweep; $O(S^3)$ for exact linear PI) to scale poorly, motivating approximate value functions in larger domains.
3. **Discrete 4-Action Grid Abstraction**: Real quadcopters move continuously in 3D with diagonal/kinematic dynamics rather than 4-connected grid hops.
