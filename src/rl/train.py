"""Train an RL agent to play football via self-play / self-improvement.

The agent (Barcelona) learns by playing full 90-minute matches against
a heuristic opponent (Madrid). After each match the agent's policy is
updated with REINFORCE + baseline from the collected transitions.

Usage:
    python src/rl/train.py          # train 2000 matches, save models/model.npz
    python run.py train             # same, via the project entry point
    python run.py train --episodes 5000 --eval-every 100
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


def evaluate(env, agent, episodes=20, render=False):
    """Play `episodes` matches with greedy actions (no learning)."""
    wins = draws = losses = 0
    total_goals_for = 0
    total_goals_against = 0
    for _ in range(episodes):
        obs = env.reset()
        done = False
        while not done:
            probs, value, *_ = agent.forward(obs)
            action = int(np.argmax(probs))
            obs, reward, done, info = env.step(action)
        gf, ga = info["score"]
        total_goals_for += gf
        total_goals_against += ga
        if gf > ga:
            wins += 1
        elif gf < ga:
            losses += 1
        else:
            draws += 1
    return {
        "wins": wins, "draws": draws, "losses": losses,
        "gf": total_goals_for / episodes, "ga": total_goals_against / episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="models/model.npz")
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_every < 1 or args.eval_episodes < 1:
        parser.error("--episodes, --eval-every, and --eval-episodes must be >= 1")

    random.seed(args.seed)
    np.random.seed(args.seed)

    env = FootballEnv(learning_team="home", quiet=True)
    obs_dim = env.reset().shape[0]
    agent = ActorCritic(obs_dim, len(ACTIONS), lr=args.lr,
                        gamma=args.gamma, entropy_coef=args.entropy,
                        seed=args.seed)

    best_win_rate = -1.0
    log = []

    for ep in range(1, args.episodes + 1):
        obs = env.reset()
        done = False
        while not done:
            action = agent.act(obs)
            obs, reward, done, info = env.step(action)
            agent.rewards.append(reward)

        agent.learn()

        if ep % args.eval_every == 0 or ep == args.episodes:
            metrics = evaluate(env, agent, episodes=args.eval_episodes)
            win_rate = metrics["wins"] / args.eval_episodes
            line = (f"ep {ep:5d} | W {metrics['wins']}  D {metrics['draws']}  "
                    f"L {metrics['losses']} | GF {metrics['gf']:.2f} "
                    f"GA {metrics['ga']:.2f} | win {win_rate:.2f}")
            print(line)
            log.append((ep, metrics.copy()))
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
                agent.save(args.out)

    print(f"\nBest win rate: {best_win_rate:.2f}")
    print(f"Model saved to {args.out}")


if __name__ == "__main__":
    main()
