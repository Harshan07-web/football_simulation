"""Side-by-side 3D evaluation benchmark: Heuristic vs --rl vs --mappo.

Usage:
    python run.py eval
    python run.py eval --episodes 10 --minutes 2 --seed 42
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics.sim3d import Match3D, PHYSICS_HZ


def evaluate_policy(mode: str, episodes: int = 6, minutes: int = 2,
                    seed: int = 0, rl_model: str = "models/model.npz",
                    mappo_model: str = "models/mappo.npz"):
    """Run N seeded 3D matches for `mode` in {'heuristic', 'rl', 'mappo'}."""
    rl_agent = None
    mappo_home = None

    if mode == "rl" and os.path.exists(rl_model):
        from rl.agent import ActorCritic
        rl_agent = ActorCritic(12, 6, seed=0)
        rl_agent.load(rl_model)
    elif mode == "mappo" and os.path.exists(mappo_model):
        from rl.ppo import ContinuousPPO, OBS_DIM_MAPPO, ACT_DIM_MAPPO
        mappo_home = ContinuousPPO(OBS_DIM_MAPPO, ACT_DIM_MAPPO)
        mappo_home.load(mappo_model)

    wins = draws = losses = 0
    gf = ga = shots_f = shots_a = 0
    xg_f = xg_a = poss_f = pass_att = pass_cmp = 0.0
    dt = 1.0 / PHYSICS_HZ

    for ep in range(episodes):
        random.seed(seed + ep)
        np.random.seed(seed + ep)
        sim = Match3D(
            rl_agent=rl_agent, rl_team="home", quiet=True,
            max_minutes=minutes, mappo_home=mappo_home, record_replay=False,
        )
        try:
            while not sim.finished:
                sim.step_physics(dt)
            gf += sim.home_goals
            ga += sim.away_goals
            if sim.home_goals > sim.away_goals:
                wins += 1
            elif sim.home_goals < sim.away_goals:
                losses += 1
            else:
                draws += 1
            hs, aws = sim.stats["home"], sim.stats["away"]
            xg_f += hs["xg"]
            xg_a += aws["xg"]
            shots_f += hs["shots"]
            shots_a += aws["shots"]
            pass_att += hs["passes_attempted"]
            pass_cmp += hs["passes_completed"]
            tot_p = max(0.01, hs["possession_seconds"] + aws["possession_seconds"])
            poss_f += hs["possession_seconds"] / tot_p * 100.0
        finally:
            sim.disconnect()

    return {
        "mode": mode,
        "episodes": episodes,
        "wins": wins, "draws": draws, "losses": losses,
        "gf": gf / episodes, "ga": ga / episodes,
        "xg_f": xg_f / episodes, "xg_a": xg_a / episodes,
        "shots_f": shots_f / episodes, "shots_a": shots_a / episodes,
        "poss": poss_f / episodes,
        "pass_pct": (pass_cmp / pass_att * 100.0) if pass_att > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--minutes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rl-model", default="models/model.npz")
    parser.add_argument("--mappo-model", default="models/mappo.npz")
    args = parser.parse_args()

    print(f"Benchmarking 3D modes ({args.episodes} matches x {args.minutes} min each)\n")
    print(f"{'Mode':<11} | {'W-D-L':<9} | {'GF-GA':<11} | {'xG':<11} | {'Poss%':<6} | {'Pass%':<6}")
    print("-" * 68)
    for mode in ("heuristic", "rl", "mappo"):
        res = evaluate_policy(
            mode, episodes=args.episodes, minutes=args.minutes,
            seed=args.seed, rl_model=args.rl_model, mappo_model=args.mappo_model,
        )
        wdl = f"{res['wins']}-{res['draws']}-{res['losses']}"
        gfa = f"{res['gf']:.2f}-{res['ga']:.2f}"
        xgs = f"{res['xg_f']:.2f}-{res['xg_a']:.2f}"
        print(f"{mode:<11} | {wdl:<9} | {gfa:<11} | {xgs:<11} | {res['poss']:5.1f}% | {res['pass_pct']:5.1f}%")


if __name__ == "__main__":
    main()
