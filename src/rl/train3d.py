"""Train or fine-tune an RL agent directly in continuous 3D PyBullet physics.

Usage:
    python run.py train3d --episodes 60 --out models/model3d.npz
    python run.py train3d --init models/model.npz --episodes 40 --out models/model.npz
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl.agent import ActorCritic
from rl.env import ACTIONS
from rl.env3d import Football3DEnv


def evaluate3d(env: Football3DEnv, agent: ActorCritic, episodes: int = 5):
    wins = draws = losses = 0
    gf_tot = ga_tot = 0
    for _ in range(episodes):
        obs = env.reset()
        done = False
        while not done:
            probs, *_ = agent.forward(obs)
            action = int(np.argmax(probs))
            obs, _, done, info = env.step(action)
        gf, ga = info["score"]
        gf_tot += gf
        ga_tot += ga
        if gf > ga:
            wins += 1
        elif gf < ga:
            losses += 1
        else:
            draws += 1
    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "gf": gf_tot / episodes,
        "ga": ga_tot / episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--minutes", type=int, default=3,
                        help="in-sim minutes per training episode")
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", default="",
                        help="optional existing model npz to fine-tune")
    parser.add_argument("--out", default="models/model3d.npz")
    args = parser.parse_args()

    if args.episodes < 1 or args.eval_every < 1 or args.eval_episodes < 1 or args.minutes < 1:
        parser.error("--episodes, --minutes, --eval-every, and --eval-episodes must be >= 1")

    random.seed(args.seed)
    np.random.seed(args.seed)

    env = Football3DEnv(
        learning_team="home", episode_minutes=args.minutes, quiet=True)
    obs_dim = env.reset().shape[0]
    agent = ActorCritic(
        obs_dim, len(ACTIONS), lr=args.lr, gamma=args.gamma,
        entropy_coef=args.entropy, seed=args.seed,
    )
    if args.init and os.path.exists(args.init):
        agent.load(args.init)
        print(f"Warm-started 3D RL from {args.init}")

    best_score = -1e9
    try:
        for ep in range(1, args.episodes + 1):
            obs = env.reset()
            done = False
            while not done:
                action = agent.act(obs)
                obs, reward, done, _ = env.step(action)
                agent.rewards.append(reward)
            agent.learn()

            if ep % args.eval_every == 0 or ep == args.episodes:
                m = evaluate3d(env, agent, episodes=args.eval_episodes)
                win_rate = m["wins"] / args.eval_episodes
                goal_diff = m["gf"] - m["ga"]
                print(
                    f"ep {ep:4d} | W {m['wins']} D {m['draws']} L {m['losses']} | "
                    f"GF {m['gf']:.2f} GA {m['ga']:.2f} | win {win_rate:.2f}"
                )
                score = win_rate * 2.0 + goal_diff
                if score > best_score:
                    best_score = score
                    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
                    agent.save(args.out)
    finally:
        env.close()

    print(f"3D RL model saved to {args.out}")


if __name__ == "__main__":
    main()
