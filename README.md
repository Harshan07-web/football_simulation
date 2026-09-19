# Football Simulation

A Python-based football match simulation engine exploring simulation modeling and reinforcement learning, built and iterated across multiple versions.

---

## Overview

This project simulates football matches programmatically, with the simulation logic evolving through successive iterations (`v1` through `v4`) as the engine's realism and complexity increase. A dedicated rendering module visualizes match state, and the simulation core models player and match behavior with an eye toward reinforcement-learning-driven decision-making.

Note: this repository is an evolving, early-stage project. The sections below describe the codebase as currently structured; details may change as the simulation and RL components mature.

---

## Architecture

```mermaid
flowchart TD
    A[main.py] -->|Entry point| B[match_sim.py]
    B -->|Core match logic| C[Simulation Engine]
    C -->|State updates| D[renderer.py]
    D -->|Visual output| E[Match Display]

    subgraph Iterative Versions
        V1[v1_simulate.py]
        V2[v2_simulate.py]
        V3[v3_simulate.py]
        V4[v4_simulate.py]
    end

    V1 -.->|Baseline simulation logic| C
    V2 -.->|Refined rules/behavior| C
    V3 -.->|Added complexity/features| C
    V4 -.->|Current iteration| C

    style A fill:#4f46e5,color:#fff
    style B fill:#10b981,color:#fff
    style C fill:#f59e0b,color:#000
    style D fill:#3b82f6,color:#fff
    style E fill:#000,color:#fff
```

---

## Repository Structure

```
football_simulation/
│
├── main.py             Entry point for running the simulation
├── match_sim.py         Core match simulation logic
├── renderer.py           Visualization/rendering of simulation state
├── v1_simulate.py        Version 1 — baseline simulation
├── v2_simulate.py        Version 2 — refined simulation
├── v3_simulate.py        Version 3 — extended simulation
├── v4_simulate.py        Version 4 — current simulation
├── LICENSE
└── README.md
```

---

## Core Concepts

- **Match Simulation** — Models the progression of a football match, including player and ball behavior over the course of play.
- **Iterative Development** — Each versioned script (`v1` through `v4`) represents a stage in the engine's evolution, allowing simulation logic to be compared and refined across iterations.
- **Rendering** — A dedicated renderer visualizes the simulated match state.
- **Reinforcement Learning Direction** — The project is tagged toward reinforcement learning, suggesting simulated matches are intended to support training or evaluating decision-making agents.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| Simulation | Custom match simulation engine |
| Visualization | Custom renderer module |
| Direction | Reinforcement learning |

---

## Local Setup

### Clone the Repository
```bash
git clone https://github.com/Harshan07-web/football_simulation.git
cd football_simulation
```

### Run the Simulation
```bash
python main.py
```

To run a specific version of the simulation logic directly:
```bash
python v4_simulate.py
```

---

## Versioning Notes

The `v1` through `v4` scripts represent successive iterations of the simulation logic rather than parallel features. When extending the project, later versions should be treated as the most current baseline, with earlier versions kept for reference and comparison.

---

## Future Improvements

- Consolidate versioned simulation scripts into a single configurable engine
- Integrate reinforcement learning agents for in-match decision-making
- Expand match statistics and analytics output
- Add automated tests for simulation consistency across versions
- Improve rendering fidelity and add replay/playback support

---

## License

This project is licensed under the MIT License.

---

## Author

**Harshan**
GitHub: [@Harshan07-web](https://github.com/Harshan07-web)
