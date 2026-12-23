"""RL environment: wraps a Match and exposes a minimal gym-like API.

reset()   -> observation (numpy vector) for the learning team
step(a)   -> advance one in-game minute; if the learning team has
             possession, action `a` decides the event; otherwise the
             opponent plays with the heuristic policy. Returns
             (obs, reward, done, info).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core.match_sim import (create_match, distance, ACTION_SHOOT, ACTION_PASS_FWD,
                            ACTION_PASS_MID, ACTION_PASS_BACK, ACTION_DRIBBLE,
                            ACTION_HOLD)

ACTIONS = [ACTION_SHOOT, ACTION_PASS_FWD, ACTION_PASS_MID,
           ACTION_PASS_BACK, ACTION_DRIBBLE, ACTION_HOLD]

# Which receiver role each directed pass action targets.
PASS_ROLES = {
    ACTION_PASS_FWD: "FWD",
    ACTION_PASS_MID: "MID",
    ACTION_PASS_BACK: "DEF",
}


class FootballEnv:
    def __init__(self, match=None, learning_team="home", quiet=True):
        self.learning_team = learning_team
        self.quiet = quiet
        self.match = match if match is not None else create_match(quiet=quiet)
        # map policy team to the match team object
        self.policy_team = self.match.home if learning_team == "home" else self.match.away
        self.match.policy = self._policy_bridge
        self.match.policy_team = self.policy_team

        self.last_obs = None
        self.done = False

    # ------------------------------------------------------------------ #
    # gym-like API
    # ------------------------------------------------------------------ #
    def reset(self):
        self.match = create_match(quiet=self.quiet)
        self.policy_team = self.match.home if self.learning_team == "home" else self.match.away
        self.match.policy = self._policy_bridge
        self.match.policy_team = self.policy_team
        self.done = False
        self.last_obs = self._obs()
        return self.last_obs

    def step(self, action):
        """Advance one minute. `action` is an int in ACTIONS or None."""
        if self.done:
            raise RuntimeError("episode finished; call reset()")

        team = self.policy_team
        in_possession = self.match.possession is team

        before = self._snapshot(team)

        # Let the agent act only when its team has the ball.
        if in_possession and action is not None:
            self.match.forced_action = action
            self.match.forced_pass_role = PASS_ROLES.get(action)
        else:
            self.match.forced_action = None
            self.match.forced_pass_role = None

        self.match.advance_minute()

        after = self._snapshot(team)
        reward = self._reward(before, after, team, in_possession)

        self.done = self.match.finished
        if self.done:
            reward += self._terminal_reward(team)

        obs = self._obs()
        self.last_obs = obs
        info = {
            "minute": self.match.minute,
            "possession": self.match.possession.name,
            "score": (self.match.home_goals, self.match.away_goals),
        }
        return obs, reward, self.done, info

    # ------------------------------------------------------------------ #
    # observation
    # ------------------------------------------------------------------ #
    def _obs(self):
        m = self.match
        team = self.policy_team
        opp = m.opponent_of(team)

        ball = m.ball_position
        attack_goal = team.attacking_goal  # (x, y) we are shooting at

        # ball carrier and their ratings
        carrier = m.ball_carrier

        def norm_x(x):
            return x / m.pitch.length

        progress = (ball[0] if attack_goal[0] > m.pitch.length / 2
                    else m.pitch.length - ball[0]) / m.pitch.length

        nearest_opp = m.closest_to_ball(opp)
        opp_dist = min(distance(ball, nearest_opp.position), 20.0) / 20.0

        # fraction of our teammates ahead of the ball (toward opp goal)
        ahead = 0.0
        for p in team.players:
            if attack_goal[0] > m.pitch.length / 2:
                ahead += 1.0 if p.position[0] > ball[0] else 0.0
            else:
                ahead += 1.0 if p.position[0] < ball[0] else 0.0
        ahead /= max(len(team.players), 1)

        score_diff = _clamp((team_goals(team) - team_goals(opp)) / 5.0, -1.0, 1.0)

        obs = np.array([
            norm_x(ball[0]),
            ball[1] / m.pitch.width,
            progress,
            carrier.shooting / 100.0,
            carrier.passing / 100.0,
            carrier.dribbling / 100.0,
            distance(ball, attack_goal) / m.pitch.length,
            opp_dist,
            ahead,
            score_diff,
            1.0 if in_possession(m, team) else 0.0,
            m.minute / 90.0,
        ], dtype=np.float64)
        return obs

    # ------------------------------------------------------------------ #
    # reward
    # ------------------------------------------------------------------ #
    def _reward(self, before, after, team, in_possession):
        if not in_possession:
            return 0.0

        r = 0.0

        my_goals = team_goals(after["team"]) - team_goals(before["team"])
        opp_goals = team_goals(after["opp"]) - team_goals(before["opp"])
        r += 2.0 * my_goals
        r -= 1.0 * opp_goals

        my = after["team_stats"]; before_my = before["team_stats"]
        o = after["opp_stats"]; before_o = before["opp_stats"]

        r += 0.5 * (my["shots_on_target"] - before_my["shots_on_target"])
        r -= 0.3 * (my["shots_off_target"] - before_my["shots_off_target"])
        r += 0.1 * (my["completed_passes"] - before_my["completed_passes"])
        r -= 0.3 * (my["failed_passes"] - before_my["failed_passes"])

        # ball progress toward the opponent goal this minute
        prog = after["progress"] - before["progress"]
        r += 0.1 * _clamp(prog, -0.3, 0.3)

        return float(r)

    def _terminal_reward(self, team):
        m = self.match
        opp = m.opponent_of(team)
        tg = team_goals(team); og = team_goals(opp)
        if tg > og:
            return 1.0
        if tg < og:
            return -1.0
        return 0.0

    # ------------------------------------------------------------------ #
    # policy bridge: called by Match.decide_event when the learning team
    # has a forced action set by the environment.
    # ------------------------------------------------------------------ #
    def _policy_bridge(self, obs, team):
        # The environment injects forced_action directly; this bridge is
        # only used if an external policy is assigned to match.policy.
        return None

    # ------------------------------------------------------------------ #
    # snapshots
    # ------------------------------------------------------------------ #
    def _snapshot(self, team):
        opp = self.match.opponent_of(team)
        ball = self.match.ball_position
        attack_goal = team.attacking_goal
        progress = (ball[0] if attack_goal[0] > self.match.pitch.length / 2
                    else self.match.pitch.length - ball[0])

        def stats(t):
            return {
                "shots": t.shots,
                "shots_on_target": t.shots_on_target,
                "shots_off_target": t.shots_off_target,
                "completed_passes": t.completed_passes,
                "failed_passes": t.failed_passes,
            }

        return {
            "team": team,
            "opp": opp,
            "team_stats": stats(team),
            "opp_stats": stats(opp),
            "progress": progress,
        }


# ---------------------------------------------------------------------- #
# small helpers
# ---------------------------------------------------------------------- #
def team_goals(team):
    return team.home_goals if hasattr(team, "home_goals") else team.goals


def in_possession(match, team):
    return match.possession is team


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))
