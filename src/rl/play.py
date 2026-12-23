"""Watch a trained RL agent play a full match.

Loads a saved model (models/model.npz) and runs one 90-minute match where
Barcelona (the learning team) acts greedily from the learned policy,
with minute-by-minute commentary printed to the console.

Usage:
    python src/rl/play.py models/model.npz [--seed N]
    python run.py watch               # watch models/model.npz
    python run.py watch models/model_v2.npz --seed 3
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core.match_sim import ACTION_NAMES
from rl.agent import ActorCritic
from rl.env import FootballEnv, ACTIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default="models/model.npz",
                        help="path to saved model npz")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed for the match")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress minute-by-minute commentary")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    env = FootballEnv(learning_team="home", quiet=args.quiet)

    obs_dim = env.reset().shape[0]
    agent = ActorCritic(obs_dim, len(ACTIONS), seed=0)
    if not os.path.exists(args.model):
        print(f"Model file {args.model} not found; playing with random policy.")
    else:
        agent.load(args.model)
        print(f"Loaded model from {args.model}")

    obs = env.reset()
    done = False
    minutes = []
    while not done:
        probs, value, *_ = agent.forward(obs)
        action = int(np.argmax(probs))
        conf = float(probs[action])
        obs, reward, done, info = env.step(action)
        if not args.quiet:
            minute = info["minute"]
            print(f"{minute:02d}' {ACTION_NAMES[action]} "
                  f"(conf {conf:.2f}) score {info['score'][0]}-{info['score'][1]}")

    gf, ga = info["score"]
    print("\n========== FULL TIME ==========")
    print(f"Barcelona {gf} - {ga} Madrid")
    print("===============================\n")


if __name__ == "__main__":
    main()
