"""Multi-agent continuous 3D environment for MAPPO + self-play training."""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics.physics_engine import PITCH_LENGTH
from physics.sim3d import Match3D, PHYSICS_HZ


class FootballMappoEnv:
    """10-agent continuous-action PyBullet football environment."""

    def __init__(self, episode_minutes=2, step_seconds=0.10,
                 opponent_policy=None, home_formation="4-4-2",
                 away_formation="4-4-2"):
        self.episode_minutes = episode_minutes
        self.step_seconds = step_seconds
        self.opponent_policy = opponent_policy
        self.match3d = Match3D(
            quiet=True,
            max_minutes=episode_minutes,
            home_formation=home_formation,
            away_formation=away_formation,
            record_replay=False,
        )
        self.done = False

    def set_opponent_policy(self, policy):
        self.opponent_policy = policy

    def reset(self):
        self.match3d.reset()
        self.done = False
        return self.match3d.get_team_mappo_obs("home")

    def step(self, home_actions: np.ndarray):
        if self.done:
            raise RuntimeError("episode finished; call reset()")

        m = self.match3d
        prev_gf, prev_ga = m.home_goals, m.away_goals
        prev_xg = m.stats["home"]["xg"]
        prev_shots = m.stats["home"]["shots"]
        prev_sot = m.stats["home"]["shots_on_target"]
        prev_passes = m.stats["home"]["passes_completed"]
        prev_tackles = m.stats["home"]["tackles_won"]
        prev_fouls = m.stats["home"]["fouls"]
        prev_bx = m.physics.get_ball_state()["position"][0]

        m.set_mappo_actions("home", home_actions)
        if self.opponent_policy is not None:
            opp_obs = m.get_team_mappo_obs("away")
            opp_act, _, _ = self.opponent_policy.act_batch(opp_obs, deterministic=False)
            m.set_mappo_actions("away", opp_act)
        else:
            m.set_mappo_actions("away", None)

        steps = max(1, round(self.step_seconds * PHYSICS_HZ))
        dt = 1.0 / PHYSICS_HZ
        for _ in range(steps):
            m.step_physics(dt)
            if m.finished:
                break

        cur_gf, cur_ga = m.home_goals, m.away_goals
        cur_xg = m.stats["home"]["xg"]
        cur_shots = m.stats["home"]["shots"]
        cur_sot = m.stats["home"]["shots_on_target"]
        cur_passes = m.stats["home"]["passes_completed"]
        cur_tackles = m.stats["home"]["tackles_won"]
        cur_fouls = m.stats["home"]["fouls"]
        ball = m.physics.get_ball_state()
        cur_bx, cur_bz = ball["position"]

        # Shared team objective + per-agent spatial shaping
        team_r = 0.0
        team_r += 6.0 * (cur_gf - prev_gf)
        team_r -= 5.0 * (cur_ga - prev_ga)
        team_r += 4.0 * max(0.0, cur_xg - prev_xg)
        team_r += 0.40 * max(0, cur_sot - prev_sot)
        team_r += 0.15 * max(0, cur_shots - prev_shots)
        team_r += 0.03 * (cur_passes - prev_passes)
        team_r += 0.08 * (cur_tackles - prev_tackles)
        team_r -= 0.12 * (cur_fouls - prev_fouls)

        if m._last_touch_team == "home" or (m._carrier and m._carrier[0] == "home"):
            prog = (cur_bx - prev_bx) / PITCH_LENGTH
            team_r += 0.60 * max(-0.15, min(0.15, prog))

        self.done = m.finished
        if self.done:
            if cur_gf > cur_ga:
                team_r += 2.5
            elif cur_gf < cur_ga:
                team_r -= 2.5

        rewards = np.full(10, team_r, dtype=np.float64)
        positions = [m.physics.get_player_state("home", i)["position"] for i in range(10)]
        min_d_ball = min(math.hypot(px - cur_bx, pz - cur_bz) for px, pz in positions)

        for i, (px, pz) in enumerate(positions):
            if m._carrier == ("home", i):
                rewards[i] += 0.02 + (0.02 if px > PITCH_LENGTH * 0.68 else 0.0)
            elif m._carrier is None or m._carrier[0] != "home":
                # Encourage nearest defender to press the ball
                d_b = math.hypot(px - cur_bx, pz - cur_bz)
                if d_b <= min_d_ball + 0.5:
                    rewards[i] += 0.015 * max(0.0, 1.0 - d_b / 20.0)
            # Small crowding penalty
            for j, (mx, mz) in enumerate(positions):
                if j != i and math.hypot(px - mx, pz - mz) < 2.2:
                    rewards[i] -= 0.01
                    break

        next_obs = m.get_team_mappo_obs("home")
        info = {
            "score": (cur_gf, cur_ga),
            "xg": (m.stats["home"]["xg"], m.stats["away"]["xg"]),
            "seconds": m.elapsed_seconds,
        }
        return next_obs, rewards, self.done, info

    def close(self):
        self.match3d.disconnect()
