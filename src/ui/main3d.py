"""3D front end for the football simulation.

Runs continuous 60Hz PyBullet physics and football rules, renders the
stadium, articulated players, and rolling ball with PyOpenGL, and
supports fixed broadcast cameras, goal replays, live xG analytics,
formation switching, timeline scrubbing, sound FX, and legacy/MAPPO RL.
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame

from physics.sim3d import Match3D, PHYSICS_HZ, FORMATION_NAMES
from render3d.renderer import Renderer3D
from ui.sound import SoundFX


def _load_rl_or_mappo(model_path: str):
    """Auto-detect ContinuousPPO vs legacy ActorCritic from .npz file."""
    data = np.load(model_path, allow_pickle=False)
    if "model_type" in data and str(data["model_type"]) == "continuous_ppo":
        from rl.ppo import ContinuousPPO, OBS_DIM_MAPPO, ACT_DIM_MAPPO
        pol = ContinuousPPO(OBS_DIM_MAPPO, ACT_DIM_MAPPO)
        pol.load(model_path)
        return "mappo", pol
    from rl.agent import ActorCritic
    ag = ActorCritic(12, 6, seed=0)
    ag.load(model_path)
    return "legacy", ag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl", action="store_true",
                        help="control home team with RL agent")
    parser.add_argument("--mappo", action="store_true",
                        help="control home outfield with continuous MAPPO policy")
    parser.add_argument("--self-play", action="store_true",
                        help="also run MAPPO on away team")
    parser.add_argument("--rl-model", default="models/model.npz",
                        help="path to RL model npz")
    parser.add_argument("--mappo-model", default="models/mappo.npz",
                        help="path to MAPPO model npz")
    parser.add_argument("--home-formation", default="4-4-2", choices=FORMATION_NAMES)
    parser.add_argument("--away-formation", default="4-4-2", choices=FORMATION_NAMES)
    parser.add_argument("--export-replay", default="",
                        help="optional path to export JSON replay log on exit")
    parser.add_argument("--headless", action="store_true",
                        help="run without rendering window")
    parser.add_argument("--minutes", type=int, default=None,
                        help="match duration in minutes (default: unlimited in 3D window, 5 in headless)")
    parser.add_argument("--no-sound", action="store_true",
                        help="disable synthesized sound effects")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    rl_agent = None
    mappo_home = None
    mappo_away = None

    if args.mappo:
        if os.path.exists(args.mappo_model):
            _, mappo_home = _load_rl_or_mappo(args.mappo_model)
            print(f"Loaded MAPPO model from {args.mappo_model}")
            if args.self_play:
                _, mappo_away = _load_rl_or_mappo(args.mappo_model)
        else:
            from rl.ppo import ContinuousPPO, OBS_DIM_MAPPO, ACT_DIM_MAPPO
            mappo_home = ContinuousPPO(OBS_DIM_MAPPO, ACT_DIM_MAPPO, seed=0)
            print(f"MAPPO model {args.mappo_model} not found; using initial policy.")
    elif args.rl:
        if os.path.exists(args.rl_model):
            kind, pol = _load_rl_or_mappo(args.rl_model)
            if kind == "mappo":
                mappo_home = pol
                print(f"Loaded MAPPO model from {args.rl_model}")
            else:
                rl_agent = pol
                print(f"Loaded RL model from {args.rl_model}")
        else:
            from rl.agent import ActorCritic
            rl_agent = ActorCritic(12, 6, seed=0)
            print(f"Model {args.rl_model} not found; using random policy.")

    max_minutes = args.minutes if args.minutes is not None else (5 if args.headless else None)
    match3d = Match3D(
        rl_agent=rl_agent,
        rl_team="home",
        quiet=True,
        max_minutes=max_minutes,
        home_formation=args.home_formation,
        away_formation=args.away_formation,
        mappo_home=mappo_home,
        mappo_away=mappo_away,
        record_replay=not args.headless,
    )

    if args.headless:
        dt = 1.0 / PHYSICS_HZ
        while not match3d.finished:
            match3d.step_physics(dt)
        print(f"\nFull time: {match3d.home_goals}-{match3d.away_goals} "
              f"(xG {match3d.stats['home']['xg']:.2f}-{match3d.stats['away']['xg']:.2f})")
        if args.export_replay:
            match3d.export_replay(args.export_replay)
        match3d.disconnect()
        return

    renderer = Renderer3D()
    renderer.init()

    sfx = SoundFX(enabled=not args.no_sound)
    sfx.init()

    running = True
    clock = pygame.time.Clock()
    accumulator = 0.0
    fixed_dt = 1.0 / PHYSICS_HZ

    prev_states = match3d.get_render_states()
    curr_states = match3d.get_render_states()
    renderer.set_states(prev_states, curr_states, 1.0)

    replay_ring = deque(maxlen=140)
    replay_frames = []
    replay_pos = 0.0
    goal_wait = 0.0
    prev_goals = (0, 0)
    scrub_idx = None

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.1)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    if scrub_idx is not None:
                        scrub_idx = None
                        match3d.paused = False
                    elif replay_frames:
                        replay_frames.clear()
                        goal_wait = 0.0
                    else:
                        match3d.paused = not match3d.paused
                elif event.key == pygame.K_s:
                    renderer.show_stats = not renderer.show_stats
                elif event.key == pygame.K_f:
                    match3d.cycle_formation("home")
                elif event.key == pygame.K_LEFTBRACKET:
                    if match3d.replay_log:
                        match3d.paused = True
                        if scrub_idx is None:
                            scrub_idx = max(0, len(match3d.replay_log) - 1)
                        scrub_idx = max(0, scrub_idx - 10)
                elif event.key == pygame.K_RIGHTBRACKET:
                    if match3d.replay_log:
                        match3d.paused = True
                        if scrub_idx is None:
                            scrub_idx = len(match3d.replay_log) - 1
                        scrub_idx = min(len(match3d.replay_log) - 1, scrub_idx + 10)
                elif event.key == pygame.K_r:
                    match3d.reset()
                    replay_ring.clear()
                    replay_frames.clear()
                    scrub_idx = None
                    goal_wait = 0.0
                    prev_goals = (0, 0)
                    prev_states = match3d.get_render_states()
                    curr_states = match3d.get_render_states()
                    renderer.set_states(prev_states, curr_states, 1.0)
                    accumulator = 0.0
                elif event.key == pygame.K_m:
                    renderer.muted = sfx.toggle_mute()
                elif event.key == pygame.K_c:
                    renderer.cycle_camera()
                elif event.key == pygame.K_1:
                    renderer.set_camera_mode(0)
                elif event.key == pygame.K_2:
                    renderer.set_camera_mode(1)
                elif event.key == pygame.K_3:
                    renderer.set_camera_mode(2)
                elif event.key == pygame.K_4:
                    renderer.set_camera_mode(3)

        display_score = (match3d.home_goals, match3d.away_goals)
        display_sec = match3d.elapsed_seconds
        display_banner = match3d.banner_text
        display_banner_on = match3d.banner_timer > 0.0

        if scrub_idx is not None and match3d.replay_log:
            rec = match3d.replay_log[scrub_idx]
            renderer.scrub_active = True
            renderer.replay_active = False
            renderer.set_states(rec["states"], rec["states"], 1.0)
            renderer.update_camera(dt)
            display_score = tuple(rec["score"])
            display_sec = rec["t"]
            display_banner = rec["banner"]
            display_banner_on = bool(display_banner)
        elif replay_frames:
            renderer.scrub_active = False
            replay_pos += dt * 27.0
            idx = int(replay_pos)
            if idx >= len(replay_frames) - 1:
                replay_frames.clear()
                renderer.replay_active = False
            else:
                frac = replay_pos - idx
                renderer.replay_active = True
                renderer.set_states(replay_frames[idx], replay_frames[idx + 1], frac)
                renderer.update_camera(dt)
                display_banner_on = True
        else:
            renderer.scrub_active = False
            renderer.replay_active = False
            if not match3d.paused and not match3d.finished:
                accumulator += dt
                while accumulator >= fixed_dt:
                    prev_states = curr_states
                    match3d.step_physics(fixed_dt)
                    curr_states = match3d.get_render_states()
                    replay_ring.append(curr_states)
                    accumulator -= fixed_dt

                cur_goals = (match3d.home_goals, match3d.away_goals)
                if cur_goals != prev_goals:
                    prev_goals = cur_goals
                    goal_wait = 0.65

                if goal_wait > 0.0:
                    goal_wait -= dt
                    if goal_wait <= 0.0 and len(replay_ring) > 10:
                        replay_frames = list(replay_ring)
                        replay_pos = 0.0

                alpha = accumulator / fixed_dt
                renderer.set_states(prev_states, curr_states, alpha)

            for cue in match3d.consume_audio_events():
                sfx.play(cue)

            renderer.update_camera(dt)

        renderer.paused = match3d.paused
        renderer.finished = match3d.finished

        renderer.draw(
            match3d.physics,
            match3d.minute,
            display_score,
            elapsed_seconds=display_sec,
            banner=display_banner,
            banner_active=display_banner_on,
            stats=match3d.stats,
            formations=(match3d.formations["home"], match3d.formations["away"]),
        )
        renderer.draw_hud_overlay()
        pygame.display.flip()

    if args.export_replay:
        match3d.export_replay(args.export_replay)
        print(f"Exported replay to {args.export_replay}")
    renderer.shutdown()
    match3d.disconnect()


if __name__ == "__main__":
    main()
