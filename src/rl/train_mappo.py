"""Train a continuous Multi-Agent PPO team policy via self-play in 3D PyBullet.

Usage:
    python run.py train-mappo --episodes 40 --out models/mappo.npz
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl.mappo_env import FootballMappoEnv
from rl.ppo import ContinuousPPO, OBS_DIM_MAPPO, ACT_DIM_MAPPO, compute_gae


def _clone_policy(src: ContinuousPPO) -> ContinuousPPO:
    dst = ContinuousPPO(
        obs_dim=src.obs_dim, act_dim=src.act_dim,
        lr=src.lr, gamma=src.gamma, gae_lambda=src.gae_lambda,
        clip_eps=src.clip_eps, entropy_coef=src.entropy_coef,
        vf_coef=src.vf_coef, max_grad_norm=src.max_grad_norm,
    )
    for name, arr in src._params().items():
        getattr(dst, name)[:] = arr.copy()
    return dst


def evaluate_mappo(env: FootballMappoEnv, policy: ContinuousPPO, episodes: int = 4):
    wins = draws = losses = 0
    gf_tot = ga_tot = xg_f = xg_a = 0.0
    prev_opp = env.opponent_policy
    env.set_opponent_policy(None)  # benchmark against heuristic opponent
    for _ in range(episodes):
        obs = env.reset()
        done = False
        while not done:
            mu, _, _, _ = policy.forward_batch(obs)
            obs, _, done, info = env.step(mu)
        gf, ga = info["score"]
        xf, xa = info["xg"]
        gf_tot += gf
        ga_tot += ga
        xg_f += xf
        xg_a += xa
        if gf > ga:
            wins += 1
        elif gf < ga:
            losses += 1
        else:
            draws += 1
    env.set_opponent_policy(prev_opp)
    return {
        "wins": wins, "draws": draws, "losses": losses,
        "gf": gf_tot / episodes, "ga": ga_tot / episodes,
        "xg_f": xg_f / episodes, "xg_a": xg_a / episodes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--minutes", type=int, default=1,
                        help="in-sim minutes per training episode")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", default="")
    parser.add_argument("--out", default="models/mappo.npz")
    args = parser.parse_args()

    if args.episodes < 1 or args.minutes < 1 or args.eval_every < 1 or args.eval_episodes < 1:
        parser.error("episodes, minutes, eval-every, and eval-episodes must be >= 1")

    random.seed(args.seed)
    np.random.seed(args.seed)

    env = FootballMappoEnv(episode_minutes=args.minutes, step_seconds=0.15)
    policy = ContinuousPPO(OBS_DIM_MAPPO, ACT_DIM_MAPPO, lr=args.lr, seed=args.seed)
    if args.init and os.path.exists(args.init):
        policy.load(args.init)
        print(f"Loaded MAPPO checkpoint from {args.init}")

    pool = [_clone_policy(policy)]
    best_metric = -1e9

    try:
        for ep in range(1, args.episodes + 1):
            # Mix heuristic opponent (50%) and historical self-play pool (50%)
            if random.random() < 0.50:
                env.set_opponent_policy(None)
            else:
                env.set_opponent_policy(random.choice(pool))

            obs = env.reset()
            done = False
            ep_obs, ep_act, ep_logp, ep_val, ep_rew, ep_done = [], [], [], [], [], []

            while not done:
                act, logp, val = policy.act_batch(obs, deterministic=False)
                next_obs, rew, done, _ = env.step(act)
                ep_obs.append(obs)
                ep_act.append(act)
                ep_logp.append(logp)
                ep_val.append(val)
                ep_rew.append(rew)
                ep_done.append(done)
                obs = next_obs

            # Compute per-agent GAE over the episode
            T = len(ep_rew)
            obs_arr = np.asarray(ep_obs, dtype=np.float64)    # (T, 10, 26)
            act_arr = np.asarray(ep_act, dtype=np.float64)    # (T, 10, 6)
            logp_arr = np.asarray(ep_logp, dtype=np.float64)  # (T, 10)
            val_arr = np.asarray(ep_val, dtype=np.float64)    # (T, 10)
            rew_arr = np.asarray(ep_rew, dtype=np.float64)    # (T, 10)
            done_arr = np.asarray(ep_done, dtype=bool)

            adv_all = np.zeros((T, 10), dtype=np.float64)
            ret_all = np.zeros((T, 10), dtype=np.float64)
            for i in range(10):
                adv_i, ret_i = compute_gae(
                    rew_arr[:, i], val_arr[:, i], done_arr,
                    last_value=0.0, gamma=policy.gamma, lam=policy.gae_lambda,
                )
                adv_all[:, i] = adv_i
                ret_all[:, i] = ret_i

            info = policy.update(
                obs_arr.reshape(-1, OBS_DIM_MAPPO),
                act_arr.reshape(-1, ACT_DIM_MAPPO),
                logp_arr.reshape(-1),
                adv_all.reshape(-1),
                ret_all.reshape(-1),
                epochs=args.ppo_epochs,
                batch_size=args.batch_size,
            )

            if ep % 5 == 0:
                pool.append(_clone_policy(policy))
                if len(pool) > 8:
                    pool.pop(0)

            if ep % args.eval_every == 0 or ep == args.episodes:
                m = evaluate_mappo(env, policy, episodes=args.eval_episodes)
                win_rate = m["wins"] / args.eval_episodes
                score = win_rate * 2.0 + (m["xg_f"] - m["xg_a"]) + (m["gf"] - m["ga"])
                print(
                    f"ep {ep:4d} | W {m['wins']} D {m['draws']} L {m['losses']} | "
                    f"GF {m['gf']:.2f} GA {m['ga']:.2f} | "
                    f"xG {m['xg_f']:.2f}-{m['xg_a']:.2f} | "
                    f"loss {info.get('loss', 0.0):.3f}"
                )
                if score > best_metric:
                    best_metric = score
                    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
                    policy.save(args.out)
    finally:
        env.close()

    print(f"MAPPO model saved to {args.out}")


if __name__ == "__main__":
    main()
