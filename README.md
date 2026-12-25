# Football Simulation

A Python football (soccer) match simulation engine with a Pygame front end
and a self-contained reinforcement-learning agent.

## Project structure

```
football_simulation/
├── run.py                # project entry point (play, headless, trials, train, watch)
├── requirements.txt      # pip install -r requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── src/
│   ├── core/             # simulation engine (match_sim.py → match.py equivalent)
│   │   └── match_sim.py  # Pitch, Player, Team, Match, create_match, actions
│   ├── ui/               # Pygame front end
│   │   ├── main.py       # window, game loop, match states
│   │   └── renderer.py   # pure drawing layer (pitch, players, ball, HUD)
│   ├── rl/               # reinforcement learning (pure numpy, no torch/gym)
│   │   ├── agent.py      # actor–critic (REINFORCE + value baseline)
│   │   ├── env.py        # gym-like wrapper around Match
│   │   ├── train.py      # self-improvement training loop
│   │   └── play.py       # watch a trained agent play
│   ├── physics/          # 3D physics engine (PyBullet)
│   │   └── physics_engine.py  # rigid-body players, dynamic ball
│   ├── render3d/         # 3D rendering layer (PyOpenGL)
│   │   └── renderer.py   # pitch, players, ball, camera
│   └── legacy/           # historical versions v1–v4 (reference only)
│       ├── v1_simulate.py
│       ├── v2_simulate.py
│       ├── v3_simulate.py
│       └── v4_simulate.py
├── models/               # trained RL models (.npz)
│   ├── model.npz
│   └── model_v2.npz
```

## Usage (all commands from the project root)

### Console match (text commentary)

```
python run.py console
```

### Graphical match (Pygame window)

```
python run.py play
```

Controls: `ESC` quit · `SPACE` pause/resume · `+` / `-` speed up / slow
down · `S` show/hide statistics panel

### Headless (one match, no window, as fast as possible)

```
python run.py headless
```

### Aggregate accuracy statistics over N matches

```
python run.py trials 200
```

### 3D match (continuous PyBullet physics + OpenGL rendering)

```
python run.py play3d
```

3D match with RL-controlled home team (unlimited continuous play):

```
python run.py play3d --rl
```

3D physics only, no window:

```
python run.py headless3d
python run.py headless3d --rl --minutes 5
```

Controls (3D window): `1`–`4` fixed camera angles · `C` cycle camera ·
`F` cycle formation (`4-4-2`/`4-3-3`/`4-2-3-1`/`3-5-2`) · `S` live xG/stats ·
`[` / `]` scrub replay timeline · `SPACE` pause/resume · `R` reset ·
`M` mute/unmute audio · `ESC` quit

Multi-agent continuous PPO mode:

```
python run.py play3d --mappo
```

### Browser 3D viewer

Watch the continuous 3D simulation directly in any web browser:

```
python run.py web
python run.py web --rl
```

### Reinforcement learning

Train an agent (2000 matches by default, saves to `models/model.npz`):

```
python run.py train
```

Train or fine-tune directly inside continuous 3D physics:

```
python run.py train3d --init models/model.npz --episodes 60 --out models/model3d.npz
python run.py train-mappo --episodes 60 --bc-episodes 12 --out models/mappo.npz
python run.py eval --episodes 10 --minutes 2
```

Train longer with custom settings:

```
python run.py train --episodes 5000 --eval-every 100 --eval-episodes 30 --seed 1
```

Train with a graphical dashboard (live win-rate graph, evaluation table,
start/stop controls, and buttons to watch the latest or best model):

```
python run.py train-ui
```

Watch a trained agent play:

```
python run.py watch               # watches models/model.npz
python run.py watch models/model_v2.npz --seed 3
python run.py watch --quiet       # suppress per-minute commentary
```

You can also run the RL scripts directly:

```
python src/rl/train.py --episodes 1000 --out models/my_model.npz
python src/rl/play.py models/model.npz --seed 7
```

## How it works

Each in-game minute resolves one event (pass / dribble / shot) for the
team in possession, chosen by the ball carrier's position: long-range
situations pass or dribble, shooting range weighs in a shot, and the
penalty area makes shooting the default. Passing and dribbling success
depend on player ratings, pass distance, and defending pressure nearby.
Shots convert by distance to goal, shooting vs. goalkeeping quality and
pressure, and can end as a goal, save, wide or blocked shot. Missed
shots and saves restart with the goalkeeper (goal-kick distribution);
goals restart with a kick-off by the conceding team. At half time the
teams change ends and the side that did not kick off the match starts
the second half.

Player ratings (shooting, passing, dribbling, goalkeeping) are on a
0–100 scale; the default fixture is Barcelona vs Madrid.

## RL agent

The agent (Barcelona) learns via self-play against a heuristic opponent
(Madrid) using a numpy actor–critic (REINFORCE + value baseline with
entropy bonus). It chooses one of six actions per minute: shoot, pass
forward/mid/back, dribble, or hold. Rewards come from goals, shots on/
off target, completed/failed passes, ball progress, and the match result.

## Requirements

Python 3.10+. Install dependencies:

```
pip install -r requirements.txt
```

This installs `pygame` (2D window), `numpy` (RL agent), `PyOpenGL`
(3D rendering), and `pybullet` (3D physics).
