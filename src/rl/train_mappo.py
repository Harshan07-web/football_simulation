"""Train a continuous Multi-Agent PPO team policy via BC warm-start + self-play.

Stage 1 (Behavioral Cloning): collects canonical trajectories from both teams
using the occlusion-aware heuristic teacher and fits the actor mean network.
Stage 2 (Critic Calibration): calibrates the value network on rollouts of the
warm-started actor before policy updates begin.
Stage 3 (MAPPO Self-Play): optimizes the shared 10-agent team policy via PPO +
GAE against a mix of heuristic and historical self-play checkpoints.

Usage:
    python run.py train-mappo --episodes 60 --bc-episodes 12 --out models/mappo.npz
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics.sim3d import Match3D, PHYSICS_HZ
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


def _collect_bc_dataset(episodes: int, minutes: int, step_seconds: float):
    """Run heuristic matches and record canonical (obs, teacher_action) pairs."""
    sim = Match3D(quiet=True, max_minutes=minutes, record_replay=False)
    steps_per_tick = max(1, round(step_seconds * PHYSICS_HZ))
    dt = 1.0 / PHYSICS_HZ
    obs_list, act_list = [], []
    try:
        for _ in range(episodes):
            sim.reset()
            while not sim.finished:
                if sim._phase == "PLAY":
                    for t in ("home", "away"):
                        obs_list.append(sim.get_team_mappo_obs(t))
                        act_list.append(sim.get_teacher_mappo_actions(t))
                for _ in range(steps_per_tick):
                    sim.step_physics(dt)
                    if sim.finished:
                        break
    finally:
        sim.disconnect()
    if not obs_list:
        return np.zeros((0, OBS_DIM_MAPPO)), np.zeros((0, ACT_DIM_MAPPO))
    return (
        np.concatenate(obs_list, axis=0),
        np.concatenate(act_list, axis=0),
    )


def evaluate_mappo(env: FootballMappoEnv, policy: ContinuousPPO, episodes: int = 4):
    wins = draws = losses = 0
    gf_tot = ga_tot = xg_f = xg_a = 0.0
    prev_opp = env.opponent_policy
    env.set_opponent_policy(None)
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


def _rollout_episode(env: FootballMappoEnv, policy: ContinuousPPO):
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

    T = len(ep_rew)
    obs_arr = np.asarray(ep_obs, dtype=np.float64)
    act_arr = np.asarray(ep_act, dtype=np.float64)
    logp_arr = np.asarray(ep_logp, dtype=np.float64)
    val_arr = np.asarray(ep_val, dtype=np.float64)
    rew_arr = np.asarray(ep_rew, dtype=np.float64)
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

    return (
        obs_arr.reshape(-1, OBS_DIM_MAPPO),
        act_arr.reshape(-1, ACT_DIM_MAPPO),
        logp_arr.reshape(-1),
        adv_all.reshape(-1),
        ret_all.reshape(-1),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=45)
    parser.add_argument("--bc-episodes", type=int, default=15,
                        help="heuristic imitation warmup episodes (0 to skip)")
    parser.add_argument("--bc-epochs", type=int, default=20)
    parser.add_argument("--minutes", type=int, default=2,
                        help="in-sim minutes per training episode")
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", default="")
    parser.add_argument("--out", default="models/mappo.npz")
    args = parser.parse_args()

    if args.episodes < 1 or args.minutes < 1 or args.eval_every < 1 or args.eval_episodes < 1:
        parser.error("episodes, minutes, eval-every, and eval-episodes must be >= 1")

    random.seed(args.seed)
    np.random.seed(args.seed)

    policy = ContinuousPPO(
        OBS_DIM_MAPPO, ACT_DIM_MAPPO,
        lr=args.lr, clip_eps=0.15, entropy_coef=0.005, seed=args.seed,
    )
    if args.init and os.path.exists(args.init):
        policy.load(args.init)
        print(f"Loaded MAPPO checkpoint from {args.init}")

    # Stage 1: Behavioral Cloning warm-start from heuristic teacher
    if args.bc_episodes > 0 and not args.init:
        bc_obs, bc_act = _collect_bc_dataset(args.bc_episodes, args.minutes, 0.10)
        bc_loss = policy.imitate_batch(
            bc_obs, bc_act, epochs=args.bc_epochs, batch_size=args.batch_size, lr=1.5e-3)
        # Tighter initial exploration noise once policy knows football shape
        policy.log_std[:] = -1.35
        print(f"BC warm-start: {len(bc_obs)} samples, loss={bc_loss:.4f}", flush=True)

    env = FootballMappoEnv(episode_minutes=args.minutes, step_seconds=0.10)
    pool = [_clone_policy(policy)]
    best_metric = -1e9

    try:
        # Stage 2: Critic calibration before PPO updates the actor
        if args.bc_episodes > 0:
            env.set_opponent_policy(None)
            c_obs, c_ret = [], []
            for _ in range(3):
                ob, _, _, _, rt = _rollout_episode(env, policy)
                c_obs.append(ob)
                c_ret.append(rt)
            vloss = policy.update_critic(
                np.concatenate(c_obs), np.concatenate(c_ret),
                epochs=6, batch_size=args.batch_size,
            )
            m0 = evaluate_mappo(env, policy, episodes=args.eval_episodes)
            print(
                f"init   | W {m0['wins']} D {m0['draws']} L {m0['losses']} | "
                f"GF {m0['gf']:.2f} GA {m0['ga']:.2f} | "
                f"xG {m0['xg_f']:.2f}-{m0['xg_a']:.2f} | vloss {vloss:.3f}",
                flush=True,
            )
            best_metric = (m0["wins"] / args.eval_episodes) * 2.0 + (m0["xg_f"] - m0["xg_a"]) + (m0["gf"] - m0["ga"])
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            policy.save(args.out)

        # Stage 3: PPO + Self-Play
        for ep in range(1, args.episodes + 1):
            env.set_opponent_policy(None if random.random() < 0.50 else random.choice(pool))
            obs_f, act_f, logp_f, adv_f, ret_f = _rollout_episode(env, policy)
            info = policy.update(
                obs_f, act_f, logp_f, adv_f, ret_f,
                epochs=args.ppo_epochs, batch_size=args.batch_size,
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
                    f"loss {info.get('loss', 0.0):.3f}",
                    flush=True,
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
