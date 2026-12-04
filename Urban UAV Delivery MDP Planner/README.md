# Urban UAV Delivery MDP Planner — Short README

> Concise submission guide explaining how to run and reproduce the project, plus external sources and reused components. For the full visual showcase, animated GIFs, and complete derivations, see the [repository root README](../README.md).

## 1. Project Overview

This project models autonomous medical drone routing in windy urban airspace as a finite **Markov Decision Process (MDP)** $(S, A, T, R, \gamma)$ and solves it from scratch using **Value Iteration** and **Policy Iteration** (exact linear evaluation via Gaussian elimination, CPS 4801 Lectures 5 & 6). Policies are benchmarked across 3 urban maps (**Downtown Wind Canyon**, **Harbor Bridge Storm**, **Midtown Skyline Maze**) against **Deterministic A\*** (Lecture 3) and **Greedy Manhattan** baselines using 2,000 seeded Monte Carlo flights (`seed = 4801`) and exact Bellman evaluation.

- **Key Result**: On Downtown Wind Canyon ($\sigma_{\text{wind}} = 40\%$, $\gamma = 0.95$, $r_{\text{living}} = -1.0$), **MDP Optimal** ($\pi^{\ast}$) achieves **100.0% delivery (0.0% crash, $V^{\ast}(s_0) = +30.27$)** vs. Deterministic A\*'s **41.2% delivery (58.8% crash, $V(s_0) = -26.07$)**, while exact linear Policy Iteration cuts Bellman Q-backups by **5.2×–8.3×** ($\max \lVert V_{\text{VI}} - V_{\text{PI}} \rVert_{\infty} \le 4.81 \times 10^{-6}$).

---

## 2. How to Run & Reproduce

All commands below are run from inside the `Urban UAV Delivery MDP Planner/` directory.

### A. Launch the Interactive Web Demo (Offline / Zero Dependencies)
Double-click or open in any modern browser (Chrome, Edge, Safari, Firefox):

```text
demo/uav_mdp_demo.html
```

- Requires **no server, no internet, and no installation**.
- Includes all 3 city maps, 4 phase-transition presets, live 20-UAV MDP vs. A\* swarm race, Value Iteration step-by-step animation, CS188 4-triangle $Q^{\ast}(s, a)$ layer, interactive map editor, and clickable **Transparent Bellman Walkthrough Inspector** (matches Python outputs within $5 \times 10^{-7}$).

### B. Reproduce All Quantitative Experiments & Transparent Example (Python 3 Stdlib Only)
```bash
python3 run_experiments.py
```

- Runs with **zero external libraries**.
- Verifies VI vs. Linear PI vs. Iterative PI equivalence, evaluates all policies over 2,000 seeded flights, runs wind & living-reward sweeps, prints the step-by-step Bellman walkthrough at cell `(3, 4)`, and writes outputs to `results/`:
  - `results/experiment_summary.json`
  - `results/transparent_example.json`
  - `results/algorithm_comparison.csv`
  - `results/policy_comparison.csv`

### C. Regenerate Static Figures (Optional — Pre-Generated in `results/figures/`)
Requires `matplotlib` and `numpy`:

```bash
python3 generate_charts.py
```

### D. Presentation Slides & Backup Recorded Demonstrations
- **Slides**: `presentation/Urban_UAV_Delivery_MDP_Presentation.pptx` (10 slides with embedded H.264 MP4 recordings and presenter notes).
- **Standalone Recorded Demos** (backup in case live demo is not used):
  - `presentation/recorded_demos/01_value_iteration_propagation.mp4`
  - `presentation/recorded_demos/02_downtown_20uav_swarm_race.mp4`
  - `presentation/recorded_demos/03_phase_transition_presets_demo.mp4`

---

## 3. Project Structure

| Path | Description | Authorship |
| :--- | :--- | :---: |
| `uav_mdp/mdp.py` | MDP formulation, Value Iteration, Policy Iteration (linear & iterative), Gaussian elimination, Bellman walkthrough | Original |
| `uav_mdp/maps.py` | 3 urban airspace maps (`downtown_canyon`, `harbor_storm`, `skyline_maze`) & landmarks | Original |
| `uav_mdp/baselines.py` | Deterministic A\* graph-search replanner & Greedy Manhattan baseline | Original |
| `uav_mdp/simulate.py` | Seeded Monte Carlo flight simulator & exact Bellman policy evaluator | Original |
| `run_experiments.py` | Zero-dependency reproducible benchmark & verification script | Original |
| `generate_charts.py` | Static high-DPI chart generator (`results/figures/fig1`–`fig4.png`) | Original |
| `demo/uav_mdp_demo.html` | Single-file offline HTML5 Canvas visualization & exact JS MDP mirror | Original |
| `results/` | Generated JSON/CSV experiment logs and pre-rendered PNG charts | Generated |
| `presentation/` | Final `.pptx` presentation deck and 3 standalone MP4 demo recordings | Original |

---

## 4. External Sources & Reused Components

- **Written from Scratch (100% Original Core AI & Visualization)**: Every MDP solver, Gaussian elimination linear solver, A\* / Greedy baseline, Monte Carlo simulator, urban airspace map, HTML5 Canvas renderer, and JS MDP solver mirror was implemented from scratch.
- **Reused Standard / External Libraries**:
  - **Python 3 Standard Library** (`heapq`, `random`, `json`, `csv`, `time`, `dataclasses`) — core simulation and solver runtime.
  - **Matplotlib & NumPy** (optional, used only in `generate_charts.py`) — rendering static PNG figures for slides.
  - **Mulberry32 PRNG** — standard 6-line public-domain deterministic 32-bit PRNG used inside `demo/uav_mdp_demo.html` so browser Monte Carlo runs are seeded and repeatable.
- **Course Theoretical References**:
  - CPS 4801 Lecture Slides (`lec03`, `lec05`, `lec06`), adapted from UC Berkeley CS188 (*Introduction to Artificial Intelligence*) and Stuart Russell & Peter Norvig, *Artificial Intelligence: A Modern Approach*.
