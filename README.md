<div align="center">

# Urban UAV Delivery MDP Planner

**Autonomous Medical Drone Routing Under Stochastic Crosswinds via Exact Value Iteration & Policy Iteration**

[![Python](https://img.shields.io/badge/Python-3.8%2B%20Stdlib%20Only-3776AB?style=for-the-badge&logo=python&logoColor=white)](#5-quick-start--reproduction)
[![Offline Web Demo](https://img.shields.io/badge/Interactive%20Demo-Offline%20HTML5%20Canvas-10B981?style=for-the-badge&logo=html5&logoColor=white)](#2-interactive-web-demo--visual-showcase)
[![Course](https://img.shields.io/badge/CPS%204801-Artificial%20Intelligence-0284C7?style=for-the-badge)](#)
[![Zero Dependencies](https://img.shields.io/badge/Core%20Solver-Zero%20External%20Deps-F59E0B?style=for-the-badge)](#6-repository-structure-authorship--external-sources)

[Live Demo Showcase](#2-interactive-web-demo--visual-showcase) •
[Problem & MDP Formulation](#1-problem-definition--formal-mdp-formulation) •
[Transparent Bellman Example](#3-transparent-bellman-walkthrough--cell-3-4-wall-bounce) •
[Quantitative Benchmarks](#4-quantitative-benchmarks--course-theory-verification) •
[Quick Start](#5-quick-start--reproduction) •
[Short Submission README](Urban%20UAV%20Delivery%20MDP%20Planner/README.md)

<br />

<img src="assets/demo_swarm_race.gif" alt="Live 20-UAV Swarm Race: MDP Optimal vs. Deterministic A* on Downtown Wind Canyon" width="760" />

<sub>Recorded 20-vs-20 UAV swarm race on <b>Downtown Wind Canyon</b>: all 20 emerald <b>MDP Optimal</b> ($\pi^{\ast}$) drones route via the sheltered Riverfront Corridor (<b>20/20 delivered, 0 crashed</b>), while coral <b>Deterministic A*</b> drones cut through the 40% crosswind canyon and repeatedly drift into the high-voltage power lines.</sub>

</div>

---

## Highlights at a Glance

| Metric | MDP Optimal ($\pi^{\ast}$) | Deterministic A\* Replanner | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Downtown Wind Canyon Delivery** | **100.00%** (0.0% crash) | 41.20% (58.8% crash) | **+56.34** exact utility gain (`+30.27` vs. `-26.07`) |
| **Harbor Bridge Storm Delivery** | **100.00%** (0.0% crash) | 69.50% (30.5% crash) | **+30.03** exact utility gain (`+39.38` vs. `+9.35`) |
| **Midtown Skyline Maze Delivery** | **99.30%** (0.7% crash) | 96.70% (3.3% crash) | **4.7×** lower crash rate (`+42.02` vs. `+39.82`) |
| **Policy Iteration vs. Value Iteration** | **6–10** outer iters | 39–104 VI sweeps | **5.2×–8.3×** fewer Q-backups; exact match ($\le 4.81 \times 10^{-6}$) |
| **Emergent Safety Maneuver at `(3, 4)`** | Aim **North** (Wall-Bounce) | Aim East (`+1.43`) | **0%** hazard drift; $Q^{\ast}(s, \text{N}) = \mathbf{+23.8134}$ |

---

## System Architecture

```mermaid
flowchart LR
    A["Urban Airspace Map (10x7)<br/>Depot S · Helipad G · Towers B<br/>Hazards X · Wind Canyons W"] --> B["MDP Transition Builder<br/>T(s, a, s') &amp; R(s, a, s')<br/>Wind Noise σ(s), γ, r_living"]
    B --> C1["Value Iteration<br/>Synchronous Bellman Backups<br/>O(S²A) per sweep"]
    B --> C2["Policy Iteration<br/>Exact Linear Eval (I - γP^π)V = R<br/>Pure-Python Gaussian Elim"]
    A --> C3["Course Baselines<br/>Deterministic A* Replanner<br/>Greedy Manhattan Reflex"]
    C1 --> D["Exact Policy Evaluation<br/>&amp; 2,000-Flight Seeded MC"]
    C2 --> D
    C3 --> D
    D --> E1["Reproducible Outputs<br/>results/*.json, *.csv<br/>High-DPI PNG Figures"]
    D --> E2["Offline HTML5 Canvas Demo<br/>Exact JS Solver Mirror (&lt; 5e-7)<br/>Live Swarm &amp; Bellman Inspector"]
```

---

## 1. Problem Definition & Formal MDP Formulation

Autonomous medical delivery UAVs operating in dense downtown airspace must balance **delivery speed** (battery drain) against **stochastic crosswind turbulence** near high-voltage power lines and storm zones. Deterministic shortest-path planners (such as A\*) ignore wind uncertainty and fly dangerously close to lethal hazards.

- **Input**: A discrete $10 \times 7$ urban airspace grid specifying a dispatch depot (`S`), hospital helipad (`G`), impassable skyscrapers (`B`), lethal high-voltage / storm hazards (`X`), calm corridors (`.`), and turbulent wind canyons (`W`), together with discount factor $\gamma$, per-step battery cost $r_{\text{living}}$, and global wind scale.
- **Expected Output**: Optimal state values $V^{\ast}(s)$, action-values $Q^{\ast}(s, a)$, and a complete optimal flight policy $\pi^{\ast}(s): S \to \lbrace \text{N}, \text{E}, \text{S}, \text{W} \rbrace$.
- **Success Criteria**: Maximize expected discounted utility $V^{\pi}(s_0)$ and delivery success rate while minimizing crash probability under stochastic crosswinds, verified via both **exact Bellman Policy Evaluation** and **2,000 seeded Monte Carlo rollouts** (`seed = 4801`).

### Formal MDP Tuple $(S, A, T, R, \gamma)$

- **States** ($S$): All passable (non-building) city grid cells $(r, c)$ — 44 to 54 non-terminal states per city map. Entering `G` or `X` terminates the episode with $V(s_{\text{term}}) = 0$.
- **Actions** ($A$): $\lbrace \text{N}, \text{E}, \text{S}, \text{W} \rbrace$. Attempting to move into map borders or skyscrapers (`B`) safely bounces the UAV back to its current cell $s$.
- **Transition Dynamics** $T(s, a, s')$: Executing action $a$ moves in the intended direction with probability $1 - \sigma(s)$ and drifts perpendicularly left or right with probability $\sigma(s)/2$ each. Default local crosswind noise is $\sigma(\text{Calm}) = 0.10$ (`90 / 5 / 5`) and $\sigma(\text{Wind Canyon}) = 0.40$ (`60 / 20 / 20`).
- **Rewards** $R(s, a, s')$ **& Discount** ($\gamma$): $+100$ upon entering `G`, $-100$ upon entering `X`, and $r_{\text{living}} = -1.0$ per non-terminal step, with default discount factor $\gamma = 0.95$.

### Bellman Optimality Equations (CPS 4801 Lectures 5 & 6)

$$
Q^{\ast}(s, a) = \sum_{s'} T(s, a, s')\left[R(s, a, s') + \gamma V^{\ast}(s')\right]
$$

$$
V^{\ast}(s) = \max_{a \in A} Q^{\ast}(s, a), \qquad \pi^{\ast}(s) = \arg\max_{a \in A} Q^{\ast}(s, a)
$$

<p align="center">
  <img src="Urban%20UAV%20Delivery%20MDP%20Planner/results/figures/fig1_map_policy_values.png" alt="Downtown Wind Canyon Optimal Policy vs Deterministic A*" width="100%" />
</p>

> **Figure 1** — Optimal $V^{\ast}(s)$ heatmap and policy $\pi^{\ast}(s)$ (left) compared against Deterministic A\* (right) on **Downtown Wind Canyon**. MDP detours along the sheltered northern Riverfront Corridor for 100.0% delivery, whereas A\* cuts through the turbulent canyon and crashes 58.8% of the time.

---

## 2. Interactive Web Demo & Visual Showcase

The project includes a completely **zero-dependency, offline single-file HTML5 Canvas application** ([`demo/uav_mdp_demo.html`](Urban%20UAV%20Delivery%20MDP%20Planner/demo/uav_mdp_demo.html)) whose JavaScript MDP engine mirrors the pure-Python core solver to within $5 \times 10^{-7}$.

<p align="center">
  <img src="assets/demo_full_ui.png" alt="Full Interactive City-Map Web Demo UI" width="100%" />
</p>

> **Interactive UI Overview** — Real-time wind / battery / $\gamma$ sliders, 4 one-click phase-transition presets, live VI vs. PI convergence monitor, animated city airspace canvas, 20-UAV swarm racer, CS188 4-triangle $Q^{\ast}(s, a)$ layer, map editor, and clickable Transparent Bellman Walkthrough Inspector.

### A. Value Iteration Step-by-Step Propagation

<p align="center">
  <img src="assets/demo_vi_propagation.gif" alt="Value Iteration step-by-step propagation animation" width="680" />
</p>

> **Convergence Animation** — Values radiate backward from the `+100` Hospital Helipad. Notice that the optimal policy $\pi^{\ast}$ stabilizes at iteration **`k = 18`**, while Value Iteration spends 86 additional sweeps (`k = 19..104`) refining decimal digits until residual $< 10^{-6}$.

### B. All 3 Urban Airspace Scenarios (20-UAV Swarm Comparisons)

| Map 1: Downtown Wind Canyon | Map 2: Harbor Bridge Storm | Map 3: Midtown Skyline Maze |
| :---: | :---: | :---: |
| <img src="assets/map_downtown_swarm.png" alt="Downtown Wind Canyon Swarm" width="300" /> | <img src="assets/map_harbor_swarm.png" alt="Harbor Bridge Storm Swarm" width="300" /> | <img src="assets/map_midtown_swarm.png" alt="Midtown Skyline Maze Swarm" width="300" /> |
| **MDP**: `100.0%` Deliv · `V* = +30.27`<br/>**A\***: `41.2%` Deliv · `V = -26.07`<br/>*Sheltered Riverfront Safe Corridor* | **MDP**: `100.0%` Deliv · `V* = +39.38`<br/>**A\***: `69.5%` Deliv · `V = +9.35`<br/>*Wide Buffered North Span* | **MDP**: `99.3%` Deliv · `V* = +42.02`<br/>**A\***: `96.7%` Deliv · `V = +39.82`<br/>*Avoids Crosswind Plaza; PI in 7 iters* |

### C. Adaptive Phase-Transition Presets (4 Presets × 3 Urban Maps)

<p align="center">
  <img src="assets/demo_phase_transitions.gif" alt="Live switching through 4 phase-transition presets on Downtown and Harbor" width="780" />
</p>

> **Live Preset Switching** — Real-time transitions across the 4 Demo Phase-Transition Presets (`Default (Windy)` → `Calm Day (0% Wind)` → `Low Battery (-12)` → `Critical Battery (-22)`) on **Downtown Wind Canyon** and **Harbor Bridge Storm**.

| 1. Default (Windy, $r = -1$) | 2. Calm Day (0% Wind) | 3. Low Battery ($r = -12$) | 4. Critical Battery ($r = -22$) |
| :---: | :---: | :---: | :---: |
| <img src="assets/preset1_default.png" alt="Preset 1 Default Windy" width="220" /> | <img src="assets/preset2_calm.png" alt="Preset 2 Calm Day" width="220" /> | <img src="assets/preset3_lowbat.png" alt="Preset 3 Low Battery" width="220" /> | <img src="assets/preset4_critbat.png" alt="Preset 4 Critical Battery" width="220" /> |
| $\pi^{\ast}(3,1) = \text{W}$<br/>Ultra-safe detour (`100%`) | $\pi^{\ast}(3,1) = \text{E}$<br/>Matches A\* (`100%`) | $\pi^{\ast}(3,1) = \text{N}$<br/>Tighter safe path (`94.5%`) | $\pi^{\ast}(3,1) = \text{E}$<br/>Canyon gamble (`50.9%` vs `41.2%`) |

#### Full 3 Maps × 4 Presets Summary Matrix

| Map Scenario | Default (Windy, $r = -1$) | Calm Day (0% Wind) | Low Battery ($r = -12$) | Critical Battery ($r = -22$) |
| :--- | :---: | :---: | :---: | :---: |
| **Downtown Wind Canyon** | Safe Riverfront (`100.0%` \| $+30.27$) | Canyon = A\* (`100.0%` \| $+55.63$) | Tight Safe (`94.5%` \| $-96.96$) | Canyon Gamble (`50.9%` vs A\* `41.2%`) |
| **Harbor Bridge Storm** | North Span (`100.0%` \| $+39.38$) | Direct Bridge = A\* (`100.0%` \| $+51.85$) | North Span (`100.0%` \| $-71.75$) | South Gamble (`69.6%` \| $-170.91$) |
| **Midtown Skyline Maze** | Outer Buffer (`99.3%` \| $+42.02$) | Shortest = A\* (`100.0%` \| $+48.26$) | Mid Buffer (`98.9%` \| $-62.55$) | Tight Corridor (`96.6%` \| $-156.53$) |

---

## 3. Transparent Bellman Walkthrough — Cell `(3, 4)` Wall-Bounce

At Wind Canyon cell $s = (3, 4)$ (`WIND`, $\sigma = 0.40$, $\gamma = 0.95$, $r_{\text{living}} = -1.0$), a skyscraper tower sits directly North at `(2, 4)` and lethal high-voltage power lines (`-100`) sit directly South at `(4, 4)`.

- **Action `E` (Deterministic A\*'s naive choice)**:

$$
Q^{\ast}(s, \text{E}) = 0.60\bigl(-1 + 0.95 \cdot 31.0596\bigr) + 0.20\bigl(-1 + 0.95 \cdot 23.8134\bigr) + 0.20\bigl(-100 + 0.95 \cdot 0\bigr) = 17.1040 + 4.3245 - 20.0000 = \mathbf{+1.4285}
$$

- **Action `N` (MDP Optimal $\pi^{\ast}(s)$ — Emergent Wall-Bounce)**:

$$
Q^{\ast}(s, \text{N}) = 0.60\bigl(-1 + 0.95 \cdot 23.8134\bigr) + 0.20\bigl(-1 + 0.95 \cdot 28.0970\bigr) + 0.20\bigl(-1 + 0.95 \cdot 31.0596\bigr) = 12.9736 + 5.1384 + 5.7013 = \mathbf{+23.8134}
$$

- **Remaining Actions**: $Q^{\ast}(s, \text{W}) = \mathbf{-0.2602}$ and $Q^{\ast}(s, \text{S}) = \mathbf{-49.1602}$ $\implies$ $V^{\ast}(3, 4) = \max_{a} Q^{\ast}(3, 4, a) = \mathbf{+23.8134}$.

Because aiming **North** deliberately bounces off the northern skyscraper (`60%`), perpendicular crosswinds can only push the drone safely West (`20%`) or East (`20%`), reducing the southward `-100` hazard probability from **20% to 0%**.

| Live Bellman Walkthrough Inspector (`demo/uav_mdp_demo.html`) | CS188 4-Triangle $Q^{\ast}(s, a)$ Zoom Around `(3, 4)` |
| :---: | :---: |
| <img src="assets/bellman_inspector_3_4.png" alt="Live Bellman Walkthrough Inspector for Cell (3,4)" height="420" /> | <img src="assets/qvalues_zoom_3_4.png" alt="4-Triangle Q*(s,a) Zoom around Cell (3,4)" width="380" /> |

> **Program Verification** — Exact numerical agreement across hand derivation, pure-Python export ([`results/transparent_example.json`](Urban%20UAV%20Delivery%20MDP%20Planner/results/transparent_example.json)), and browser JS inspector ($\max \lVert \Delta V \rVert_{\infty} < 5 \times 10^{-7}$).

---

## 4. Quantitative Benchmarks & Course Theory Verification

### A. Policy Comparison Across All 3 Urban Maps (2,000 Seeded Flights Each, Seed = `4801`)

| Map Scenario | Policy | Delivery Rate | Crash Rate | MC Return ($\pm$ SE) | Exact $V^{\pi}(s_0)$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Downtown Wind Canyon** | **MDP Optimal** ($\pi^{\ast}$) | **100.00%** | **0.00%** | **+30.22 ± 0.11** | **+30.27** |
| Downtown Wind Canyon | Deterministic A\* Replanner | 41.20% | 58.80% | -24.18 ± 1.26 | -26.07 |
| Downtown Wind Canyon | Greedy Manhattan | 41.15% | 58.85% | -23.59 ± 0.86 | -23.89 |
| **Harbor Bridge Storm** | **MDP Optimal** ($\pi^{\ast}$) | **100.00%** | **0.00%** | **+39.47 ± 0.12** | **+39.38** |
| Harbor Bridge Storm | Deterministic A\* Replanner | 69.50% | 30.50% | +7.99 ± 1.21 | +9.35 |
| Harbor Bridge Storm | Greedy Manhattan | 69.70% | 30.30% | +7.57 ± 1.20 | +7.57 |
| **Midtown Skyline Maze** | **MDP Optimal** ($\pi^{\ast}$) | **99.30%** | **0.70%** | **+41.70 ± 0.28** | **+42.02** |
| Midtown Skyline Maze | Deterministic A\* Replanner | 96.70% | 3.30% | +39.32 ± 0.49 | +39.82 |
| Midtown Skyline Maze | Greedy Manhattan | 96.20% | 3.80% | +38.89 ± 0.51 | +39.70 |

<p align="center">
  <img src="Urban%20UAV%20Delivery%20MDP%20Planner/results/figures/fig3_policy_mc_comparison.png" alt="2,000-Flight Monte Carlo Policy Comparison" width="100%" />
</p>

### B. Wind Turbulence & Living-Reward Sensitivity Analysis

<p align="center">
  <img src="Urban%20UAV%20Delivery%20MDP%20Planner/results/figures/fig4_wind_living_sensitivity.png" alt="Wind Turbulence and Battery Cost Sensitivity Analysis" width="100%" />
</p>

- **Wind Tipping Point**: At $0\%$ wind, MDP coincides with A\* ($+55.63$). Once canyon drift reaches **$\ge 10\%$**, MDP switches to the Riverfront Corridor and maintains $V^{\ast}(s_0) > +27$ even at $60\%$ turbulence, while A\* collapses to $-49.25$ ($83.5\%$ crashes).
- **3-Phase Battery Transitions**: Sweeping per-step battery cost from $-0.2$ to $-25.0$ produces three crisp optimal regimes — ultra-safe `W` buffer ($0\%$ crash), tighter `N` safe corridor ($5.5\%$ crash), and emergency canyon gamble ($\sim 49\%$ crash) — purely from Bellman optimality.

### C. Algorithm Efficiency: Value Iteration vs. Policy Iteration (Linear Solver, Lec 6 Slide 18)

| Map Scenario | Flyable States | VI Iters (Policy Fixed @) | VI Q-Backups | PI Outer Iters | PI Q-Backups | Speedup | Max $\lVert V_{\text{VI}} - V_{\text{PI}} \rVert_{\infty}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Downtown Wind Canyon** | 44 | 104 (**Iter 18**) | 18,304 | **10** | **2,200** | **8.3×** | $4.81 \times 10^{-6}$ |
| **Harbor Bridge Storm** | 53 | 39 (**Iter 14**) | 8,268 | **6** | **1,590** | **5.2×** | $5.45 \times 10^{-7}$ |
| **Midtown Skyline Maze** | 54 | 70 (**Iter 11**) | 15,120 | **7** | **1,890** | **8.0×** | $2.95 \times 10^{-6}$ |

<p align="center">
  <img src="Urban%20UAV%20Delivery%20MDP%20Planner/results/figures/fig2_vi_vs_pi_convergence.png" alt="Value Iteration vs Policy Iteration Convergence and Q-Backups" width="100%" />
</p>

> **Course Insight Verified (CPS 4801 Lecture 6)**: On Downtown Wind Canyon, **82.7%** of Value Iteration sweeps (iterations 19–104) refine value decimals *after* the optimal policy $\pi^{\ast}$ has already stabilized at iteration 18. Exact linear Policy Evaluation $(I - \gamma P^{\pi})V^{\pi} = R^{\pi}$ eliminates this waste and cuts Q-backups by **5.2×–8.3×**.

---

## 5. Quick Start & Reproduction

### A. Launch the Offline Interactive Web Demo (No Install Required)
Open directly in any modern browser (Chrome, Edge, Safari, Firefox):

```text
Urban UAV Delivery MDP Planner/demo/uav_mdp_demo.html
```

### B. Run the Zero-Dependency Python Experiment Suite
```bash
cd "Urban UAV Delivery MDP Planner"
python3 run_experiments.py
```
Reproduces all quantitative tables and the transparent Bellman walkthrough in `results/` (`experiment_summary.json`, `transparent_example.json`, `algorithm_comparison.csv`, `policy_comparison.csv`) using Python 3 standard library only.

### C. Regenerate High-DPI Charts (Optional)
Requires `matplotlib` and `numpy` (all 4 charts are already pre-generated in `results/figures/`):
```bash
cd "Urban UAV Delivery MDP Planner"
python3 generate_charts.py
```

### D. Presentation Slides & Recorded Demos
- **PowerPoint Deck (with embedded MP4 demos & presenter notes)**: [`Urban_UAV_Delivery_MDP_Presentation.pptx`](Urban%20UAV%20Delivery%20MDP%20Planner/presentation/Urban_UAV_Delivery_MDP_Presentation.pptx)
- **Standalone Recorded Demos**:
  - [`01_value_iteration_propagation.mp4`](Urban%20UAV%20Delivery%20MDP%20Planner/presentation/recorded_demos/01_value_iteration_propagation.mp4)
  - [`02_downtown_20uav_swarm_race.mp4`](Urban%20UAV%20Delivery%20MDP%20Planner/presentation/recorded_demos/02_downtown_20uav_swarm_race.mp4)
  - [`03_phase_transition_presets_demo.mp4`](Urban%20UAV%20Delivery%20MDP%20Planner/presentation/recorded_demos/03_phase_transition_presets_demo.mp4)

---

## 6. Repository Structure, Authorship & External Sources

```text
.
├── README.md                                              # Full visual project showcase (this file)
├── assets/                                                # Optimized demo GIFs & UI captures for README
└── Urban UAV Delivery MDP Planner/                        # Self-contained Canvas submission package
    ├── README.md                                          # Concise short README (course submission spec)
    ├── uav_mdp/
    │   ├── __init__.py                                    # Package exports
    │   ├── maps.py                                        # 3 urban airspace maps & landmarks (original)
    │   ├── mdp.py                                         # MDP, VI, Linear & Iter PI, walkthrough (original)
    │   ├── baselines.py                                   # A* replanner & Greedy Manhattan (original)
    │   └── simulate.py                                    # Seeded Monte Carlo simulator (original)
    ├── run_experiments.py                                 # Zero-dependency experiment suite (original)
    ├── generate_charts.py                                 # Matplotlib figure generator (original)
    ├── demo/
    │   └── uav_mdp_demo.html                              # Offline interactive HTML5 Canvas demo (original)
    ├── presentation/
    │   ├── Urban_UAV_Delivery_MDP_Presentation.pptx       # 10-slide presentation with embedded videos
    │   └── recorded_demos/                                # 3 standalone MP4 demo recordings
    └── results/
        ├── experiment_summary.json                        # Full reproducible numeric outputs
        ├── transparent_example.json                       # Term-by-term Bellman walkthrough JSON
        ├── algorithm_comparison.csv                       # VI vs. PI comparison table
        ├── policy_comparison.csv                          # 2,000-MC policy comparison table
        └── figures/                                       # Pre-generated high-DPI PNG charts (fig1–fig4)
```

### Authorship & External Sources
- **Written from Scratch (100% Original Implementation)**: All MDP solvers (`value_iteration`, `policy_iteration`, `policy_evaluation`, `policy_evaluation_linear` with partial-pivoting Gaussian elimination, `bellman_walkthrough`), deterministic `A*` and `Greedy` baselines, Monte Carlo simulator, 3 city airspace maps, HTML5 Canvas interactive UI, and exact JavaScript MDP solver mirror.
- **External Libraries & References**:
  - **Python Standard Library** (`heapq`, `random`, `json`, `csv`, `time`, `dataclasses`) — core solver and simulation runtime.
  - **Matplotlib & NumPy** (optional, used exclusively in `generate_charts.py`) — static PNG chart rendering.
  - **Mulberry32 PRNG** (6-line public-domain deterministic 32-bit PRNG) — repeatable browser Monte Carlo runs in `demo/uav_mdp_demo.html`.
  - **Course Theoretical References**: CPS 4801 Lectures 3, 5, and 6 (adapted from UC Berkeley CS188 *Introduction to Artificial Intelligence* and Russell & Norvig, *Artificial Intelligence: A Modern Approach*).

---

## 7. Known Limitations

1. **Offline Planning / Known Dynamics Assumption**: Both Value Iteration and Policy Iteration assume exact prior knowledge of $T(s, a, s')$ and $R(s, a, s')$. Real urban micro-gusts change dynamically; unknown dynamics require **online Reinforcement Learning** (e.g., Q-learning, CPS 4801 Lecture 6).
2. **Tabular State-Space Scaling**: Adding continuous battery state-of-charge, 3D altitude layers, or velocity multiplies $\lvert S \rvert$, causing tabular dynamic programming ($O(\lvert S \rvert^2 \lvert A \rvert)$ per VI sweep; $O(\lvert S \rvert^3)$ for exact linear PI) to scale poorly and motivating feature-based approximate value functions.
3. **Discrete 4-Action 2D Grid Abstraction**: Real quadcopters move continuously in 3D with diagonal headings, aerodynamic inertia, and multi-agent collision avoidance rather than 4-connected cell hops.
