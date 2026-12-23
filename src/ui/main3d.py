"""3D front end for the football simulation.

Runs PyBullet physics at a fixed timestep, advances the match_sim
minute-by-minute logic, and renders everything with PyOpenGL. RL
policies can control the home team's players.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame
from pygame.locals import *

from core.match_sim import (
    create_match, ACTION_SHOOT, ACTION_PASS_FWD, ACTION_PASS_MID,
    ACTION_PASS_BACK, ACTION_DRIBBLE, ACTION_HOLD,
)
from physics.physics_engine import (
    PhysicsEngine, build_world, PITCH_LENGTH, PITCH_WIDTH,
)
from render3d.renderer import Renderer3D

PHYSICS_HZ = 60.0
TICKS_PER_MINUTE = 4


class Match3D:
    """Combines match_sim logic with 3D physics."""

    def __init__(self, rl_agent=None, rl_team="home", quiet=True):
        self.match = create_match(quiet=quiet)
        self.rl_agent = rl_agent
        self.rl_team = rl_team
        self.quiet = quiet
        self.paused = False

        self.physics = build_world(self.match.home, self.match.away)

        self.physics_steps_per_minute = int(PHYSICS_HZ / TICKS_PER_MINUTE)
        self.steps_since_minute = 0

        self.minute = 0
        self.home_goals = 0
        self.away_goals = 0
        self.finished = False

    def reset(self):
        self.match = create_match(quiet=self.quiet)
        self.physics = build_world(self.match.home, self.match.away)
        self.steps_since_minute = 0
        self.minute = 0
        self.home_goals = 0
        self.away_goals = 0
        self.finished = False

    def _obs_for_rl(self):
        m = self.match
        team = self.match.home if self.rl_team == "home" else self.match.away

        ball = self.physics.get_ball_state()
        ball_x, ball_z = ball["position"]
        attack_goal_x = PITCH_LENGTH if team.attacking_goal[0] > 52.5 else 0.0

        carrier = None
        carrier_idx = 0
        for i, pl in enumerate(team.players):
            ps = self.physics.get_player_state(self.rl_team, i)
            bx, bz = ball["position"]
            px, pz = ps["position"]
            if math.hypot(px - bx, pz - bz) < 1.5:
                carrier = pl
                carrier_idx = i
                break

        if carrier is None:
            carrier = team.players[0]
            cx, cz = self.physics.get_player_state(self.rl_team, 0)["position"]
        else:
            cx, cz = ball["position"]

        progress = (ball_x if attack_goal_x > 52.5 else PITCH_LENGTH - ball_x) / PITCH_LENGTH

        obs = np.array([
            ball_x / PITCH_LENGTH,
            ball_z / PITCH_WIDTH,
            progress,
            carrier.shooting / 100.0,
            carrier.passing / 100.0,
            carrier.dribbling / 100.0,
            math.hypot(ball_x - attack_goal_x, ball_z - 34.0) / PITCH_LENGTH,
            0.0,
            0.5,
            0.0,
            1.0 if m.possession is team else 0.0,
            m.minute / 90.0,
        ], dtype=np.float64)
        return obs

    def step_physics(self, dt):
        steps = int(dt * PHYSICS_HZ)
        for _ in range(steps):
            self.physics.step()
        self.steps_since_minute += steps

    def advance_minute_if_ready(self):
        if self.steps_since_minute >= self.physics_steps_per_minute:
            self.steps_since_minute -= self.physics_steps_per_minute
            self._resolve_match_minute()

    def _resolve_match_minute(self):
        m = self.match
        team = m.possession

        rl_in_possession = (self.rl_agent is not None and
                            team is (self.match.home if self.rl_team == "home"
                                     else self.match.away))

        action = None
        if rl_in_possession:
            obs = self._obs_for_rl()
            probs, value, *_ = self.rl_agent.forward(obs)
            action = int(np.argmax(probs))

        if action is not None:
            m.forced_action = action
            m.forced_pass_role = {ACTION_PASS_FWD: "FWD",
                                  ACTION_PASS_MID: "MID",
                                  ACTION_PASS_BACK: "DEF"}.get(action)
        else:
            m.forced_action = None
            m.forced_pass_role = None

        m.advance_minute()
        self._sync_physics_to_match()

        self.minute = m.minute
        self.home_goals = m.home_goals
        self.away_goals = m.away_goals
        self.finished = m.finished

    def _sync_physics_to_match(self):
        m = self.match
        for team_name, team in (("home", m.home), ("away", m.away)):
            for i, pl in enumerate(team.players):
                self.physics.set_player_position(team_name, i, pl.position)
            self.physics.set_player_position(team_name, len(team.players),
                                             team.goalkeeper.position)

        bx, bz = m.ball_position
        self.physics.set_ball_position((bx, bz))

        if m.finished or (m.minute > 0 and
                (m.home_goals != self.home_goals or
                 m.away_goals != self.away_goals)):
            self.physics.set_ball_position((52.5, 34.0))

    def get_render_states(self):
        return self.physics.get_all_states()

    def disconnect(self):
        self.physics.disconnect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl", action="store_true",
                        help="control home team with RL agent")
    parser.add_argument("--rl-model", default="models/model.npz",
                        help="path to RL model npz")
    parser.add_argument("--headless", action="store_true",
                        help="run without rendering window")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)

    rl_agent = None
    if args.rl:
        from rl.agent import ActorCritic
        rl_agent = ActorCritic(12, 6, seed=0)
        if os.path.exists(args.rl_model):
            rl_agent.load(args.rl_model)
            print(f"Loaded RL model from {args.rl_model}")
        else:
            print(f"Model {args.rl_model} not found; using random policy.")

    match3d = Match3D(rl_agent=rl_agent, rl_team="home", quiet=True)

    if args.headless:
        while not match3d.finished:
            match3d.step_physics(1.0 / PHYSICS_HZ)
            match3d.advance_minute_if_ready()
        print(f"\nFull time: {match3d.home_goals}-{match3d.away_goals}")
        match3d.disconnect()
        return

    renderer = Renderer3D()
    renderer.init()

    running = True
    clock = pygame.time.Clock()
    accumulator = 0.0
    fixed_dt = 1.0 / PHYSICS_HZ

    prev_states = match3d.get_render_states()
    curr_states = match3d.get_render_states()

    while running:
        dt = clock.tick(60) / 1000.0
        accumulator += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    match3d.paused = not match3d.paused
                elif event.key == pygame.K_r:
                    renderer.cam_follow = True
                elif event.key == pygame.K_c:
                    renderer.cam_follow = not renderer.cam_follow

        if not match3d.paused and renderer.cam_follow:
            rel = pygame.mouse.get_rel()
            renderer.cam_yaw += rel[0] * 0.2
            renderer.cam_pitch = max(-80, min(80,
                renderer.cam_pitch - rel[1] * 0.2))

        if not match3d.paused and not match3d.finished:
            while accumulator >= fixed_dt:
                match3d.step_physics(fixed_dt)
                accumulator -= fixed_dt
                match3d.advance_minute_if_ready()

            prev_states = curr_states
            curr_states = match3d.get_render_states()
            alpha = accumulator / fixed_dt
            renderer.set_states(prev_states, curr_states, alpha)

        renderer._handle_camera_input(dt)

        score = (match3d.home_goals, match3d.away_goals)
        renderer.draw(match3d.physics, match3d.minute, score)
        renderer.draw_hud_overlay()
        pygame.display.flip()

    renderer.shutdown()
    match3d.disconnect()


if __name__ == "__main__":
    main()

