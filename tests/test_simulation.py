"""Comprehensive regression tests for core sim, physics, MAPPO, 3D UI, and web server."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import unittest
from urllib.request import Request, urlopen

import numpy as np
import pygame
from OpenGL.GL import GL_NO_ERROR, glGetError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from core.match_sim import (
    ACTION_DRIBBLE, ACTION_PASS_FWD, ACTION_SHOOT, create_match,
)
from physics.physics_engine import (
    BALL_RADIUS, PITCH_LENGTH, PITCH_WIDTH, PLAYER_RADIUS, build_world,
)
from physics.sim3d import Match3D, PHYSICS_HZ, FORMATION_NAMES
from render3d.renderer import Renderer3D
from rl.agent import ActorCritic
from rl.env import FootballEnv
from rl.env3d import Football3DEnv
from rl.eval_bench import evaluate_policy
from rl.mappo_env import FootballMappoEnv
from rl.ppo import ContinuousPPO, OBS_DIM_MAPPO, ACT_DIM_MAPPO, compute_gae
from ui.sound import SoundFX
from web.server import WebMatchServer


class TestCoreMatchSim(unittest.TestCase):
    def test_dribble_and_shot_probabilities(self):
        random.seed(123)
        m = create_match(quiet=True)
        dribbler = m.closest_to_ball(m.possession)
        opp = m.closest_to_ball(m.opponent_of(m.possession))
        opp.position = dribbler.position
        successes = 0
        for _ in range(100):
            m.ball_position = dribbler.position
            m.possession = m.home
            dribbler = m.closest_to_ball(m.home)
            opp.position = dribbler.position
            before_x = dribbler.position[0]
            m.simulate_dribble()
            if m.possession is m.home and dribbler.position[0] != before_x:
                successes += 1
        self.assertGreater(successes, 30)

    def test_halftime_swaps_ends_and_clears_forced_action(self):
        random.seed(1)
        m = create_match(quiet=True)
        orig_home_att = m.home.attacking_goal
        m.policy = lambda obs, t: None
        m.policy_team = m.home
        while m.minute < 45:
            m.forced_action = ACTION_DRIBBLE
            m.advance_minute()
        self.assertTrue(m.half_time)
        self.assertNotEqual(m.home.attacking_goal, orig_home_att)
        self.assertIsNone(m.forced_action)

    def test_print_stats_zero_possession_safe(self):
        m = create_match(quiet=True)
        m.print_stats()


class TestRLAgentAndPPO(unittest.TestCase):
    def test_actor_critic_finite_difference_gradients(self):
        agent = ActorCritic(4, 3, lr=0.01, gamma=0.99, entropy_coef=0.1, seed=7)
        obs = np.array([0.2, 0.5, 0.7, 0.9])
        probs_before, val_before, *_ = agent.forward(obs)
        ret = 5.0
        adv = ret - val_before

        def loss_fn(ag):
            probs, val, *_ = ag.forward(obs)
            ent = -float((probs * np.log(probs + 1e-12)).sum())
            return (val - ret) ** 2 - np.log(probs[1] + 1e-12) * adv - ag.entropy_coef * ent

        saved = {k: v.copy() for k, v in agent._params().items()}
        eps = 1e-6
        num_grads = {}
        for k, arr in saved.items():
            g = np.zeros_like(arr)
            it = np.nditer(arr, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                orig = arr[idx]
                getattr(agent, k)[idx] = orig + eps
                lp = loss_fn(agent)
                getattr(agent, k)[idx] = orig - eps
                lm = loss_fn(agent)
                getattr(agent, k)[idx] = orig
                g[idx] = (lp - lm) / (2.0 * eps)
                it.iternext()
            num_grads[k] = g

        agent.states = [obs]
        agent.actions = [1]
        agent.rewards = [ret]
        agent.values = [val_before]
        agent.learn()

        max_err = 0.0
        for k, orig_arr in saved.items():
            implied = (orig_arr - getattr(agent, k)) / agent.lr
            max_err = max(max_err, float(np.max(np.abs(implied - num_grads[k]))))
        self.assertLess(max_err, 1e-5)

        probs_after, *_ = agent.forward(obs)
        self.assertGreater(probs_after[1], probs_before[1])

    def test_continuous_ppo_finite_difference_gradients_and_gae(self):
        rng = np.random.default_rng(12)
        ppo = ContinuousPPO(obs_dim=8, act_dim=4, clip_eps=0.2,
                            entropy_coef=0.05, vf_coef=0.5, seed=3)
        obs = rng.normal(0.0, 0.5, (6, 8))
        acts = rng.uniform(-0.8, 0.8, (6, 4))
        _, old_lp, _ = ppo.act_batch(obs, deterministic=False)
        # Perturb slightly so ratio != 1 while staying unclipped
        old_lp = old_lp + rng.uniform(-0.02, 0.02, size=6)
        advs = np.array([1.2, -0.8, 0.5, -1.1, 0.3, 0.7])
        rets = np.array([2.0, -1.0, 0.5, -0.4, 1.1, 0.9])

        _, grads, _ = ppo.compute_loss_and_grads(obs, acts, old_lp, advs, rets)
        eps = 1e-6
        max_err = 0.0
        for name, param in ppo._params().items():
            it = np.nditer(param, flags=["multi_index"])
            # Check up to 16 entries per array for speed, full array for vectors
            checked = 0
            while not it.finished and (param.ndim == 1 or checked < 16):
                idx = it.multi_index
                orig = param[idx]
                param[idx] = orig + eps
                lp, _, _ = ppo.compute_loss_and_grads(obs, acts, old_lp, advs, rets)
                param[idx] = orig - eps
                lm, _, _ = ppo.compute_loss_and_grads(obs, acts, old_lp, advs, rets)
                param[idx] = orig
                num_g = (lp - lm) / (2.0 * eps)
                max_err = max(max_err, abs(float(grads[name][idx]) - num_g))
                checked += 1
                it.iternext()
        self.assertLess(max_err, 1e-5)

        g_adv, g_ret = compute_gae([1.0, 0.0, 2.0], [0.5, 0.4, 0.3],
                                   [False, False, True], last_value=0.0)
        self.assertEqual(g_adv.shape, (3,))
        self.assertTrue(np.all(np.isfinite(g_ret)))

    def test_football_env_episode_runs(self):
        env = FootballEnv(quiet=True)
        obs = env.reset()
        self.assertEqual(obs.shape, (12,))
        done = False
        steps = 0
        while not done:
            obs, reward, done, _ = env.step(ACTION_PASS_FWD)
            self.assertEqual(obs.shape, (12,))
            self.assertTrue(np.isfinite(reward))
            steps += 1
        self.assertEqual(steps, 90)


class TestPhysicsAndSim3D(unittest.TestCase):
    def test_magnus_curve_drag_and_ballistic_prediction(self):
        m = create_match(quiet=True)
        eng = build_world(m.home, m.away)
        try:
            # Launch airborne ball with zero side-spin vs positive omega_y spin
            eng.set_ball_height_and_position(20.0, 1.0, 34.0, (0.0, 0.0, 0.0))
            eng.kick_ball_3d((22.0, 6.0, 0.0), (0.0, 18.0, 0.0))
            pred = eng.predict_ball_crossing_x(35.0, max_time=1.2)
            self.assertIsNotNone(pred)
            for _ in range(45):
                eng.step()
            b = eng.get_ball_state()
            # Positive omega_y moving +X curves toward -Z (z < 34.0)
            self.assertLess(b["position"][1], 33.4)
        finally:
            eng.disconnect()

    def test_pitch_plane_and_goalpost_collision(self):
        m = create_match(quiet=True)
        eng = build_world(m.home, m.away)
        try:
            eng.set_ball_position((60.0, 34.0))
            for _ in range(60):
                eng.step()
            b = eng.get_ball_state()
            self.assertAlmostEqual(b["height"], BALL_RADIUS, delta=0.02)

            eng.set_ball_position((102.0, 34.0 - 3.66))
            eng.kick_ball_3d((15.0, 0.4, 0.0))
            for _ in range(30):
                eng.step()
            b2 = eng.get_ball_state()
            self.assertLess(b2["position"][0], 105.0)
        finally:
            eng.disconnect()

    def test_sim3d_collisions_geometry_fouls_xg_formations_and_replay(self):
        random.seed(11)
        np.random.seed(11)
        sim = Match3D(quiet=True, max_minutes=None, home_formation="4-3-3")
        try:
            self.assertEqual(sim.formations["home"], "4-3-3")
            sim.cycle_formation("home")
            self.assertEqual(sim.formations["home"], "4-2-3-1")

            # Physical player separation check
            sim.physics.set_player_position("home", 0, (40.0, 34.0))
            sim.physics.set_player_position("away", 0, (40.1, 34.0))
            sim._resolve_player_collisions(1.0 / PHYSICS_HZ)
            p_h = sim.physics.get_player_state("home", 0)["position"]
            p_a = sim.physics.get_player_state("away", 0)["position"]
            self.assertGreaterEqual(math.hypot(p_a[0] - p_h[0], p_a[1] - p_h[1]),
                                    2.0 * PLAYER_RADIUS - 0.05)

            # Geometric xG sanity: close central tap-in > contested long shot
            xg_close = sim._compute_shot_xg("home", (PITCH_LENGTH - 6.0, 34.0))
            xg_far = sim._compute_shot_xg("home", (PITCH_LENGTH - 28.0, 12.0))
            self.assertGreater(xg_close, xg_far)

            # Geometry-driven foul from behind
            sim._setup_kickoff("home")
            sim._carrier = ("home", 8)
            sim._facing["home"][8] = 0.0
            sim._vel["home"][8] = (2.0, 0.0)
            sim.physics.set_player_position("home", 8, (70.0, 34.0))
            sim.physics.set_ball_position((70.58, 34.0))
            # Opponent crashes into carrier from behind faster than ball reach
            sim.physics.set_player_position("away", 2, (69.9, 34.0))
            sim._facing["away"][2] = 0.0
            sim._vel["away"][2] = (8.0, 0.0)
            sim._update_ball_control_and_saves(1.0 / PHYSICS_HZ)
            self.assertEqual(sim._phase, "FREE_KICK")
            self.assertEqual(sim._restart_team, "home")

            # Passing-lane occlusion check
            sim._setup_kickoff("home")
            sim.physics.set_player_position("away", 4, (50.0, 34.0))
            occ = sim._lane_clearance(40.0, 34.0, 60.0, 34.0, "away")
            self.assertLess(occ, 0.5)

            # Replay log & JSON export
            for _ in range(15):
                sim.step_physics(1.0 / PHYSICS_HZ)
            self.assertGreater(len(sim.replay_log), 0)
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                tmp_path = tf.name
            try:
                sim.export_replay(tmp_path)
                with open(tmp_path, "r", encoding="utf-8") as fh:
                    rep = json.load(fh)
                self.assertGreater(len(rep["frames"]), 0)
            finally:
                os.remove(tmp_path)
        finally:
            sim.disconnect()

    def test_mappo_and_3d_envs(self):
        env3 = Football3DEnv(learning_team="home", episode_minutes=1, step_seconds=0.35)
        try:
            obs = env3.reset()
            self.assertEqual(obs.shape, (12,))
            obs, r, _, _ = env3.step(ACTION_SHOOT)
            self.assertTrue(np.isfinite(r))
        finally:
            env3.close()

        menv = FootballMappoEnv(episode_minutes=1, step_seconds=0.15)
        pol = ContinuousPPO(OBS_DIM_MAPPO, ACT_DIM_MAPPO, seed=0)
        try:
            mobs = menv.reset()
            self.assertEqual(mobs.shape, (10, OBS_DIM_MAPPO))
            act, _, _ = pol.act_batch(mobs)
            next_obs, rew, _, _ = menv.step(act)
            self.assertEqual(next_obs.shape, (10, OBS_DIM_MAPPO))
            self.assertEqual(rew.shape, (10,))
            self.assertTrue(np.all(np.isfinite(rew)))
        finally:
            menv.close()

        # Verify Match3D directly with live MAPPO self-play policies + BC imitation
        sim_mp = Match3D(quiet=True, mappo_home=pol, mappo_away=pol)
        try:
            obs_t = sim_mp.get_team_mappo_obs("home")
            teach_t = sim_mp.get_teacher_mappo_actions("home")
            self.assertEqual(teach_t.shape, (10, ACT_DIM_MAPPO))
            bc_loss = pol.imitate_batch(obs_t, teach_t, epochs=3, batch_size=10, lr=1e-3)
            self.assertTrue(np.isfinite(bc_loss))
            v_loss = pol.update_critic(obs_t, np.zeros(10), epochs=2, batch_size=10)
            self.assertTrue(np.isfinite(v_loss))
            for _ in range(30):
                sim_mp.step_physics(1.0 / PHYSICS_HZ)
            self.assertGreater(sim_mp.elapsed_seconds, 0.4)
        finally:
            sim_mp.disconnect()

        # Verify evaluation benchmark runner
        bench = evaluate_policy("heuristic", episodes=1, minutes=1, seed=0)
        self.assertEqual(bench["episodes"], 1)
        self.assertGreaterEqual(bench["poss"], 0.0)


class TestRenderer3DAndWebServer(unittest.TestCase):
    def test_renderer3d_all_cameras_stats_and_sound(self):
        sim = Match3D(quiet=True)
        orig_set_mode = pygame.display.set_mode
        pygame.display.set_mode = lambda size, flags=0: orig_set_mode(size, flags | pygame.HIDDEN)
        r = Renderer3D(640, 360)
        try:
            r.init()
            sfx = SoundFX(enabled=True)
            sfx.init()
            for cue in ("kick", "whistle", "post", "goal"):
                sfx.play(cue)
            self.assertTrue(sfx.toggle_mute())
            for _ in range(30):
                sim.step_physics(1.0 / PHYSICS_HZ)
            st = sim.get_render_states()
            r.set_states(st, st, 1.0)
            r.update_camera(0.1)
            r.show_stats = True
            r.scrub_active = True
            for mode in range(4):
                r.set_camera_mode(mode)
                r.draw(
                    sim.physics, sim.minute, (sim.home_goals, sim.away_goals),
                    elapsed_seconds=sim.elapsed_seconds,
                    banner="GOAL! MESSI", banner_active=True,
                    stats=sim.stats, formations=("4-4-2", "4-3-3"),
                )
                r.draw_hud_overlay()
                self.assertEqual(glGetError(), GL_NO_ERROR)
        finally:
            pygame.display.set_mode = orig_set_mode
            r.shutdown()
            sim.disconnect()

    def test_web_server_http_sse_replay_and_controls(self):
        srv = WebMatchServer(host="127.0.0.1", port=0, rl=False, mappo=True, seed=3)
        url = srv.start()
        try:
            with urlopen(url + "/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("pitchCanvas", html)
                self.assertIn("scrubRange", html)

            with urlopen(url + "/api/state", timeout=5) as resp:
                state = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(state["players"]["home"]), 11)
                self.assertIn("stats", state)
                self.assertIn("xg", state["stats"]["home"])

            with urlopen(url + "/api/replay?index=0", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                rframe = json.loads(resp.read().decode("utf-8"))
                self.assertIn("ball", rframe)

            with urlopen(url + "/stream", timeout=5) as resp:
                line = resp.readline().decode("utf-8").strip()
                self.assertTrue(line.startswith("data: "))

            for body in (
                {"action": "pause"},
                {"action": "set_formation", "value": "4-3-3"},
                {"action": "toggle_mappo"},
            ):
                req = Request(
                    url + "/api/control",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(res["ok"])
            self.assertIsNone(srv._sim_error)
        finally:
            srv.stop()


if __name__ == "__main__":
    unittest.main()
