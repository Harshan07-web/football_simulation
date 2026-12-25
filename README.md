# Football Simulation

A Python football (soccer) match simulation engine with a Pygame front end and a self-contained reinforcement-learning agent.

## Overview

The project simulates 90-minute football matches between two teams (default fixture: Barcelona vs Madrid). Each in-game minute resolves one event (pass, dribble, or shot) for the team in possession, chosen by the ball carrier's position. Long-range situations favor passing or dribbling, shooting range weighs in a shot, and the penalty area makes shooting the default. Passing and dribbling success depend on player ratings, pass distance, and defending pressure nearby. Shots convert by distance to goal, shooting vs goalkeeping quality and pressure, and can end as a goal, save, wide, or blocked shot.

Player ratings (shooting, passing, dribbling, goalkeeping) are on a 0-100 scale.

## Project structure

```
football_simulation/
│
├── run.py                    Project entry point (play, headless, trials, train, watch)
├── requirements.txt          pip install -r requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── src/
│   ├── core/                 Simulation engine
│   │   └── match_sim.py      Pitch, Player, Team, Match, create_match, actions
│   ├── ui/                   Pygame front end (2D)
│   │   ├── main.py           Window, game loop, match states
│   │   ├── renderer.py       Pure drawing layer (pitch, players, ball, HUD)
│   │   ├── main3d.py         3D window (PyBullet + OpenGL)
│   │   ├── sound.py          Audio
│   │   └── train_ui.py       Graphical training dashboard
│   ├── rl/                   Reinforcement learning (pure numpy, no torch/gym)
│   │   ├── agent.py          Actor-critic (REINFORCE + value baseline)
│   │   ├── env.py            Gym-like wrapper around Match
│   │   ├── train.py          Self-improvement training loop
│   │   ├── play.py           Watch a trained agent play
│   │   ├── ppo.py            Continuous PPO
│   │   ├── train3d.py        Train/fine-tune RL directly in 3D physics
│   │   ├── train_mappo.py    Multi-agent PPO via self-play
│   │   ├── eval_bench.py     Benchmark Heuristic vs RL vs MAPPO
│   │   ├── env3d.py          3D environment wrapper
│   │   └── mappo_env.py      Multi-agent 3D environment
│   ├── physics/              3D physics engine (PyBullet)
│   │   ├── physics_engine.py Rigid-body players, dynamic ball
│   │   └── sim3d.py          3D match simulation
│   ├── render3d/             3D rendering layer (PyOpenGL)
│   │   └── renderer.py       Pitch, players, ball, camera
│   ├── web/                  Browser 3D viewer server
│   │   ├── server.py         Web server for browser-based 3D match viewing
│   │   └── index.html        Browser viewer page
│   └── legacy/               Historical versions v1-v4 (reference only)
│       ├── v1_simulate.py
│       ├── v2_simulate.py
│       ├── v3_simulate.py
│       └── v4_simulate.py
├── models/                   Trained RL models
│   ├── model.npz
│   └── mappo.npz
├── tests/                    Tests
│   └── test_simulation.py
```

## Requirements

Python 3.10 or later. Install dependencies:

```bash
pip install -r requirements.txt
```

This installs:

- `pygame` (2D window)
- `numpy` (RL agent)
- `PyOpenGL` (3D rendering)
- `PyOpenGL-accelerate` (3D rendering acceleration)
- `pybullet` (3D physics)

## Usage

All commands run from the project root.

### Console match (text commentary)

```bash
python run.py console
```

### Graphical match (Pygame 2D window)

```bash
python run.py play
```

Controls: `ESC` quit · `SPACE` pause/resume · `+` / `-` speed up / slow down · `S` show/hide statistics panel

### Headless (one match, no window, as fast as possible)

```bash
python run.py headless
```

### Aggregate statistics over N matches

```bash
python run.py trials 200
```

### 3D match (continuous PyBullet physics + OpenGL rendering)

```bash
python run.py play3d
```

3D match with RL-controlled home team:

```bash
python run.py play3d --rl
```

3D physics only, no window:

```bash
python run.py headless3d
python run.py headless3d --rl --minutes 5
```

Controls (3D window): `1`-`4` fixed camera angles · `C` cycle camera · `F` cycle formation (4-4-2 / 4-3-3 / 4-2-3-1 / 3-5-2) · `S` live xG/stats · `[` / `]` scrub replay timeline · `SPACE` pause/resume · `R` reset · `M` mute/unmute audio · `ESC` quit

### Multi-agent continuous PPO mode

```bash
python run.py play3d --mappo
```

### Browser 3D viewer

Watch the continuous 3D simulation directly in any web browser:

```bash
python run.py web
python run.py web --rl
```

### Reinforcement learning

Train an agent (2000 matches by default, saves to `models/model.npz`):

```bash
python run.py train
```

Train with custom settings:

```bash
python run.py train --episodes 5000 --eval-every 100 --eval-episodes 30 --seed 1
```

Train or fine-tune directly inside continuous 3D physics:

```bash
python run.py train3d --init models/model.npz --episodes 60 --out models/model3d.npz
python run.py train-mappo --episodes 60 --bc-episodes 12 --out models/mappo.npz
```

Benchmark policies:

```bash
python run.py eval --episodes 10 --minutes 2
```

Train with a graphical dashboard (live win-rate graph, evaluation table, start/stop controls, buttons to watch the latest or best model):

```bash
python run.py train-ui
```

Watch a trained agent play:

```bash
python run.py watch               # watches models/model.npz
python run.py watch models/model_v2.npz --seed 3
python run.py watch --quiet       # suppress per-minute commentary
```

You can also run the RL scripts directly:

```bash
python src/rl/train.py --episodes 1000 --out models/my_model.npz
python src/rl/play.py models/model.npz --seed 7
```

## How it works

Each in-game minute resolves one event (pass / dribble / shot) for the team in possession, chosen by the ball carrier's position:

- Long-range situations: pass or dribble.
- Shooting range: shot is weighed in.
- Penalty area: shooting is the default.

Passing and dribbling success depend on player ratings, pass distance, and defending pressure nearby. Shots convert by distance to goal, shooting vs goalkeeping quality and pressure, and can end as a goal, save, wide, or blocked shot. Missed shots and saves restart with the goalkeeper (goal-kick distribution); goals restart with a kick-off by the conceding team. At half time the teams change ends and the side that did not kick off the match starts the second half.

### RL agent

The agent (Barcelona) learns via self-play against a heuristic opponent (Madrid) using a numpy actor-critic (REINFORCE + value baseline with entropy bonus). It chooses one of six actions per minute: shoot, pass forward/mid/back, dribble, or hold. Rewards come from goals, shots on/off target, completed/failed passes, ball progress, and the match result.

## Running tests

```bash
python -m pytest tests/
```

Or:

```bash
python tests/test_simulation.py
```

## License

This project is licensed under the MIT License. See LICENSE.

## Author

Harshan — https://github.com/Harshan07-web

---

### Items you may want to add

- Add a `requirements-dev.txt` with test dependencies (pytest) if you expand the test suite.
- Document the exact observation and action spaces used by the RL agent for contributors who want to retrain or modify the policy.
- Add screenshots or a short GIF of the 2D and 3D match views.
- Add a `docker-compose.yml` or `Dockerfile` if you want to ship the 3D viewer with PyBullet and OpenGL dependencies pre-installed.
- Add a `CONTRIBUTING.md` with guidelines for RL training experiments.
