"""Gym-like continuous 3D RL environment wrapping Match3D.

Allows training or fine-tuning ActorCritic(12, 6) directly inside the
60Hz PyBullet football simulation with real ball physics and rules.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics.physics_engine import PITCH_LENGTH
from physics.sim3d import Match3D, PHYSICS_HZ
from rl.env import ACTIONS


class _ActionBridge:
    """Adapter queried by Match3D when the learning team decides an action."""

    def __init__(self, n_actions: int):
        self.n_actions = n_actions
        self.action = 0
        self.calls = 0

    def forward(self, obs):
        self.calls += 1
        probs = np.zeros(self.n_actions, dtype=np.float64)
        probs[self.action] = 1.0
        return probs, 0.0


class Football3DEnv:
    """Continuous 3D football RL environment backed by PyBullet Match3D."""

    def __init__(self, learning_team="home", episode_minutes=3,
                 step_seconds=0.35, quiet=True):
        self.learning_team = learning_team
        self.episode_minutes = episode_minutes
        self.step_seconds = step_seconds
        self.quiet = quiet
        self._bridge = _ActionBridge(len(ACTIONS))
        self.match3d = Match3D(
            rl_agent=self._bridge,
            rl_team=learning_team,
            quiet=quiet,
            max_minutes=episode_minutes,
        )
        self.done = False

    def reset(self):
        self.match3d.reset()
        self.done = False
        self._bridge.calls = 0
        return self.match3d._obs_for_rl()

    def _progress(self):
        bx, _ = self.match3d.physics.get_ball_state()["position"]
        if self.learning_team == "home":
            return bx / PITCH_LENGTH
        return (PITCH_LENGTH - bx) / PITCH_LENGTH

    def _scores(self):
        if self.learning_team == "home":
            return self.match3d.home_goals, self.match3d.away_goals
        return self.match3d.away_goals, self.match3d.home_goals

    def step(self, action):
        if self.done:
            raise RuntimeError("episode finished; call reset()")

        self._bridge.action = int(action)
        prev_gf, prev_ga = self._scores()
        prev_prog = self._progress()
        prev_poss = (self.match3d._carrier is not None
                     and self.match3d._carrier[0] == self.learning_team)
        prev_calls = self._bridge.calls

        steps = max(1, round(self.step_seconds * PHYSICS_HZ))
        dt = 1.0 / PHYSICS_HZ
        for _ in range(steps):
            self.match3d.step_physics(dt)
            if self.match3d.finished:
                break

        cur_gf, cur_ga = self._scores()
        cur_prog = self._progress()
        cur_poss = (self.match3d._carrier is not None
                    and self.match3d._carrier[0] == self.learning_team)

        reward = 0.0
        reward += 3.0 * (cur_gf - prev_gf)
        reward -= 2.0 * (cur_ga - prev_ga)
        if cur_poss or self._bridge.calls > prev_calls:
            reward += 0.20 * max(-0.2, min(0.2, cur_prog - prev_prog))
        if cur_poss and not prev_poss:
            reward += 0.05
        elif prev_poss and not cur_poss and cur_gf == prev_gf:
            reward -= 0.04

        self.done = self.match3d.finished
        if self.done:
            if cur_gf > cur_ga:
                reward += 2.0
            elif cur_gf < cur_ga:
                reward -= 2.0

        obs = self.match3d._obs_for_rl()
        info = {
            "minute": self.match3d.minute,
            "seconds": self.match3d.elapsed_seconds,
            "score": (self.match3d.home_goals, self.match3d.away_goals),
        }
        return obs, float(reward), self.done, info

    def close(self):
        self.match3d.disconnect()
