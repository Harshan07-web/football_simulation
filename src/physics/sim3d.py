"""Continuous real-time 60Hz 3D football simulation & rules engine.

Features:
- Continuous 60Hz PyBullet rigid-body ball physics (air drag + Magnus curve)
- Physical player-to-player collisions, shoulder battles, and stamina
- Geometry-driven tackles, fouls, yellow/red cards, free kicks & penalties
- FIFA Law 11 offsides, throw-ins, corners, and goal kicks
- Occlusion-aware passing & through-balls + ballistic GK interception
- Switchable tactical formations (4-4-2, 4-3-3, 4-2-3-1, 3-5-2)
- Physics-grounded Expected Goals (xG), live telemetry, & replay recording
- Dual RL support: legacy ActorCritic(12,6) and continuous Multi-Agent PPO
"""

from __future__ import annotations

import json
import math
import random
import numpy as np
import pybullet as p

from core.match_sim import (
    create_match, clamp,
    ACTION_SHOOT, ACTION_PASS_FWD, ACTION_PASS_MID,
    ACTION_PASS_BACK, ACTION_DRIBBLE, ACTION_HOLD,
)
from physics.physics_engine import (
    PhysicsEngine, PITCH_LENGTH, PITCH_WIDTH,
    PLAYER_RADIUS, BALL_RADIUS, GOAL_WIDTH, GOAL_HEIGHT,
)

PHYSICS_HZ = 60.0
GOAL_HALF_W = GOAL_WIDTH / 2.0
PITCH_CENTER_Z = PITCH_WIDTH / 2.0

FORMATIONS = {
    "4-4-2": [
        ("DEF", 0.18, 11.0), ("DEF", 0.18, 27.0), ("DEF", 0.18, 41.0), ("DEF", 0.18, 57.0),
        ("MID", 0.48, 11.0), ("MID", 0.46, 27.0), ("MID", 0.46, 41.0), ("MID", 0.48, 57.0),
        ("FWD", 0.76, 25.0), ("FWD", 0.76, 43.0),
    ],
    "4-3-3": [
        ("DEF", 0.18, 10.0), ("DEF", 0.18, 26.0), ("DEF", 0.18, 42.0), ("DEF", 0.18, 58.0),
        ("MID", 0.45, 20.0), ("MID", 0.40, 34.0), ("MID", 0.45, 48.0),
        ("FWD", 0.75, 12.0), ("FWD", 0.79, 34.0), ("FWD", 0.75, 56.0),
    ],
    "4-2-3-1": [
        ("DEF", 0.17, 10.0), ("DEF", 0.17, 26.0), ("DEF", 0.17, 42.0), ("DEF", 0.17, 58.0),
        ("MID", 0.38, 24.0), ("MID", 0.38, 44.0),
        ("MID", 0.60, 12.0), ("MID", 0.62, 34.0), ("MID", 0.60, 56.0),
        ("FWD", 0.80, 34.0),
    ],
    "3-5-2": [
        ("DEF", 0.18, 18.0), ("DEF", 0.18, 34.0), ("DEF", 0.18, 50.0),
        ("MID", 0.46, 8.0),  ("MID", 0.42, 24.0), ("MID", 0.40, 34.0),
        ("MID", 0.42, 44.0), ("MID", 0.46, 60.0),
        ("FWD", 0.76, 26.0), ("FWD", 0.76, 42.0),
    ],
}
FORMATION_NAMES = list(FORMATIONS.keys())


def _angle_lerp(current: float, target: float, rate: float) -> float:
    diff = (target - current + math.pi) % (2.0 * math.pi) - math.pi
    return current + diff * min(1.0, rate)


def _point_to_segment_dist(px: float, pz: float,
                           ax: float, az: float,
                           bx: float, bz: float) -> float:
    abx, abz = bx - ax, bz - az
    len2 = abx * abx + abz * abz
    if len2 < 1e-8:
        return math.hypot(px - ax, pz - az)
    t = clamp(((px - ax) * abx + (pz - az) * abz) / len2, 0.0, 1.0)
    cx, cz = ax + t * abx, az + t * abz
    return math.hypot(px - cx, pz - cz)


def _point_in_triangle(px: float, pz: float,
                       ax: float, az: float,
                       bx: float, bz: float,
                       cx: float, cz: float) -> bool:
    def sign(x1, z1, x2, z2, x3, z3):
        return (x1 - x3) * (z2 - z3) - (x2 - x3) * (z1 - z3)
    d1 = sign(px, pz, ax, az, bx, bz)
    d2 = sign(px, pz, bx, bz, cx, cz)
    d3 = sign(px, pz, cx, cz, ax, az)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


class Match3D:
    """Real-time 60Hz 3D football simulation backed by PyBullet."""

    def __init__(self, rl_agent=None, rl_team="home", quiet=True,
                 max_minutes=None, home_formation="4-4-2",
                 away_formation="4-4-2", mappo_home=None, mappo_away=None,
                 record_replay=True):
        self.rl_agent = rl_agent
        self.rl_team = rl_team
        self.mappo_policies = {"home": mappo_home, "away": mappo_away}
        self.quiet = quiet
        self.max_minutes = max_minutes
        self.paused = False
        self.record_replay = record_replay

        self.formations = {
            "home": home_formation if home_formation in FORMATIONS else "4-4-2",
            "away": away_formation if away_formation in FORMATIONS else "4-4-2",
        }
        self.mentality = {"home": "balanced", "away": "balanced"}

        self.match = create_match(quiet=quiet)
        self._apply_formation_slots("home", self.formations["home"])
        self._apply_formation_slots("away", self.formations["away"])

        self.physics = PhysicsEngine(timestep=1.0 / PHYSICS_HZ)
        self.physics.reset()
        self._populate_physics_players()

        self.elapsed_seconds = 0.0
        self.minute = 0
        self.home_goals = 0
        self.away_goals = 0
        self.finished = False

        self._vel = {"home": [(0.0, 0.0)] * 11, "away": [(0.0, 0.0)] * 11}
        self._facing = {"home": [0.0] * 11, "away": [math.pi] * 11}
        self._stride = {"home": [0.0] * 11, "away": [0.0] * 11}
        self._kick_anim = {"home": [0.0] * 11, "away": [0.0] * 11}
        self._tackle_cd = {"home": [0.0] * 11, "away": [0.0] * 11}
        self._stamina = {"home": [1.0] * 11, "away": [1.0] * 11}
        self._cards = {"home": [0] * 11, "away": [0] * 11}
        self._sent_off = {"home": [False] * 11, "away": [False] * 11}
        self._gk_dive = {"home": 0.0, "away": 0.0}

        self._carrier = None
        self._last_kicker = None
        self._kick_lockout = 0.0
        self._decision_timer = 0.0
        self._last_touch_team = "home"
        self._last_touch_name = ""
        self._stuck_timer = 0.0
        self._pending_offside = None
        self._pending_pass = None       # (team, receiver_idx) for pass stat tracking
        self._pending_shot = None       # team_name if ball currently traveling from shot
        self._post_cd = 0.0

        # MAPPO continuous actions cache (updated at 10Hz)
        self._mappo_timer = 0.0
        self._mappo_actions = {"home": None, "away": None}

        # Match analytics & xG
        self.stats = self._new_stats()

        # Rules / set-piece state machine
        self._phase = "PLAY"
        self._phase_timer = 0.0
        self._restart_team = "home"
        self._restart_pos = (PITCH_LENGTH / 2.0, PITCH_CENTER_Z)
        self._set_piece_taker = None

        self.banner_text = "KICK OFF"
        self.banner_timer = 1.8
        self._audio_events = []

        # Compact 20Hz replay trace for frame scrubbing & JSON export
        self._replay_tick = 0
        self.replay_log = []

        self._setup_kickoff("home")

    # ------------------------------------------------------------------ #
    # formation & stats helpers
    # ------------------------------------------------------------------ #
    def _new_stats(self):
        def side():
            return {
                "xg": 0.0,
                "shots": 0,
                "shots_on_target": 0,
                "passes_attempted": 0,
                "passes_completed": 0,
                "tackles_won": 0,
                "fouls": 0,
                "yellow_cards": 0,
                "red_cards": 0,
                "offsides": 0,
                "corners": 0,
                "possession_seconds": 0.0,
            }
        return {"home": side(), "away": side()}

    def _apply_formation_slots(self, team_name: str, form_name: str):
        slots = FORMATIONS[form_name]
        team = self._team_obj(team_name)
        for i, pl in enumerate(team.players):
            role, line, width = slots[i]
            pl.role = role
            pl.base_line = line
            pl.base_width = width

    def set_formation(self, team_name: str, form_name: str):
        if form_name in FORMATIONS and team_name in ("home", "away"):
            self.formations[team_name] = form_name
            self._apply_formation_slots(team_name, form_name)
            lbl = self._team_obj(team_name).name.upper()
            self._set_banner(f"{lbl} FORMATION: {form_name}", 1.5)

    def cycle_formation(self, team_name: str = "home"):
        cur = self.formations.get(team_name, "4-4-2")
        nxt = FORMATION_NAMES[(FORMATION_NAMES.index(cur) + 1) % len(FORMATION_NAMES)]
        self.set_formation(team_name, nxt)
        return nxt

    def _team_obj(self, team_name: str):
        return self.match.home if team_name == "home" else self.match.away

    def _player_obj(self, team_name: str, idx: int):
        t = self._team_obj(team_name)
        return t.players[idx] if idx < len(t.players) else t.goalkeeper

    def _all_players(self, team_name: str):
        t = self._team_obj(team_name)
        return t.players + [t.goalkeeper]

    def _populate_physics_players(self):
        for team_name in ("home", "away"):
            for i, pl in enumerate(self._all_players(team_name)):
                self.physics.add_player(team_name, i, pl.position)

    def reset(self):
        if self.physics is not None:
            self.physics.disconnect()
        self.match = create_match(quiet=self.quiet)
        self._apply_formation_slots("home", self.formations["home"])
        self._apply_formation_slots("away", self.formations["away"])

        self.physics = PhysicsEngine(timestep=1.0 / PHYSICS_HZ)
        self.physics.reset()
        self._populate_physics_players()

        self.elapsed_seconds = 0.0
        self.minute = 0
        self.home_goals = 0
        self.away_goals = 0
        self.finished = False
        self._stamina = {"home": [1.0] * 11, "away": [1.0] * 11}
        self._cards = {"home": [0] * 11, "away": [0] * 11}
        self._sent_off = {"home": [False] * 11, "away": [False] * 11}
        self._gk_dive = {"home": 0.0, "away": 0.0}
        self._mappo_timer = 0.0
        self._mappo_actions = {"home": None, "away": None}
        self.stats = self._new_stats()
        self._audio_events.clear()
        self.replay_log.clear()
        self._replay_tick = 0
        self.banner_text = "KICK OFF"
        self.banner_timer = 1.8
        self._setup_kickoff(random.choice(["home", "away"]))

    def consume_audio_events(self):
        events = list(self._audio_events)
        self._audio_events.clear()
        return events

    def _emit_audio(self, kind: str):
        if len(self._audio_events) < 16:
            self._audio_events.append(kind)

    def _kickoff_position(self, team_name: str, idx: int) -> tuple[float, float]:
        if self._sent_off[team_name][idx]:
            return (PITCH_LENGTH / 2.0, -2.0 if team_name == "home" else PITCH_WIDTH + 2.0)
        pl = self._player_obj(team_name, idx)
        own_x = 0.0 if team_name == "home" else PITCH_LENGTH
        dir_x = 1.0 if team_name == "home" else -1.0

        if idx == 10:
            return (own_x + dir_x * 2.5, PITCH_CENTER_Z)

        own_line = clamp(pl.base_line * 0.56, 0.10, 0.45)
        x = own_x + dir_x * (PITCH_LENGTH * own_line)
        z = clamp(pl.base_width, 5.0, PITCH_WIDTH - 5.0)

        if math.hypot(x - PITCH_LENGTH / 2.0, z - PITCH_CENTER_Z) < 10.0:
            x = PITCH_LENGTH / 2.0 - dir_x * 10.5
        return (x, z)

    def _setup_kickoff(self, kicking_team: str):
        cx, cz = PITCH_LENGTH / 2.0, PITCH_CENTER_Z
        kicker_idx = next((i for i in (8, 9, 7, 5, 0)
                           if not self._sent_off[kicking_team][i]), 0)
        for team_name in ("home", "away"):
            default_facing = 0.0 if team_name == "home" else math.pi
            for i in range(11):
                pos = self._kickoff_position(team_name, i)
                if team_name == kicking_team and i == kicker_idx:
                    dir_x = 1.0 if team_name == "home" else -1.0
                    pos = (cx - dir_x * 0.75, cz)
                self.physics.set_player_position(team_name, i, pos)
                self._vel[team_name][i] = (0.0, 0.0)
                self._facing[team_name][i] = default_facing
                self._kick_anim[team_name][i] = 0.0
                self._tackle_cd[team_name][i] = 0.0
            self._gk_dive[team_name] = 0.0

        self.physics.set_ball_position((cx, cz))
        self._carrier = (kicking_team, kicker_idx)
        self._last_kicker = None
        self._kick_lockout = 0.0
        self._decision_timer = 0.25
        self._last_touch_team = kicking_team
        self._pending_offside = None
        self._pending_pass = None
        self._pending_shot = None
        self._stuck_timer = 0.0
        self._phase = "PLAY"
        self._phase_timer = 0.0
        self._emit_audio("whistle")

    # ------------------------------------------------------------------ #
    # main step
    # ------------------------------------------------------------------ #
    def step_physics(self, dt: float):
        if self.paused or self.finished or dt <= 0.0:
            return

        steps = max(1, round(dt * PHYSICS_HZ))
        step_dt = 1.0 / PHYSICS_HZ
        for _ in range(steps):
            self._step_one(step_dt)

    def _step_one(self, dt: float):
        if self.finished:
            return

        self.elapsed_seconds += dt
        self.minute = int(self.elapsed_seconds // 60)
        if self.max_minutes is not None and self.minute >= self.max_minutes:
            self.finished = True
            self._set_banner("FULL TIME", 5.0)
            self._emit_audio("whistle")
            return

        if self.banner_timer > 0.0:
            self.banner_timer = max(0.0, self.banner_timer - dt)
        if self._post_cd > 0.0:
            self._post_cd = max(0.0, self._post_cd - dt)

        for team_name in ("home", "away"):
            if abs(self._gk_dive[team_name]) > 0.01:
                self._gk_dive[team_name] *= max(0.0, 1.0 - dt * 2.5)
            else:
                self._gk_dive[team_name] = 0.0
            for i in range(11):
                if self._kick_anim[team_name][i] > 0.0:
                    self._kick_anim[team_name][i] = max(
                        0.0, self._kick_anim[team_name][i] - dt)
                if self._tackle_cd[team_name][i] > 0.0:
                    self._tackle_cd[team_name][i] = max(
                        0.0, self._tackle_cd[team_name][i] - dt)

        if self._kick_lockout > 0.0:
            self._kick_lockout = max(0.0, self._kick_lockout - dt)

        if self._phase == "GOAL_CELEBRATION":
            self._phase_timer -= dt
            self._slow_all_players(dt)
            self._recover_stamina(dt * 2.0)
            self.physics.step()
            self._record_replay_frame()
            if self._phase_timer <= 0.0:
                conceding = "away" if self._restart_team == "away" else "home"
                self._setup_kickoff(conceding)
                self._set_banner("KICK OFF", 1.2)
            return

        if self._phase in ("THROW_IN", "CORNER", "GOAL_KICK", "FREE_KICK", "PENALTY"):
            self._step_set_piece(dt)
            self._recover_stamina(dt)
            self.physics.step()
            self._record_replay_frame()
            return

        # Live PLAY phase
        poss_team = self._carrier[0] if self._carrier is not None else self._last_touch_team
        self.stats[poss_team]["possession_seconds"] += dt

        self._update_mappo_actions(dt)
        self._update_ball_control_and_saves(dt)
        self._step_player_ai(dt)
        self._resolve_player_collisions(dt)
        self._resolve_carrier_decision(dt)
        self.physics.step()
        self._check_woodwork_hit()
        self._check_rules_and_bounds(dt)
        self._record_replay_frame()

    def _record_replay_frame(self):
        if not self.record_replay:
            return
        self._replay_tick += 1
        if self._replay_tick % 3 != 0:
            return
        if len(self.replay_log) >= 36000:
            self.replay_log.pop(0)
        st = self.get_render_states()
        self.replay_log.append({
            "t": round(self.elapsed_seconds, 2),
            "score": [self.home_goals, self.away_goals],
            "banner": self.banner_text if self.banner_timer > 0.0 else "",
            "states": st,
        })

    def export_replay(self, path: str):
        payload = {
            "home": self.match.home.name,
            "away": self.match.away.name,
            "frames": self.replay_log,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))

    def _set_banner(self, text: str, duration: float = 1.8):
        self.banner_text = text
        self.banner_timer = duration

    def _recover_stamina(self, dt: float):
        for team_name in ("home", "away"):
            for i in range(11):
                self._stamina[team_name][i] = min(
                    1.0, self._stamina[team_name][i] + dt * 0.05)

    def _slow_all_players(self, dt: float):
        for team_name in ("home", "away"):
            for i in range(11):
                vx, vz = self._vel[team_name][i]
                vx *= 0.90
                vz *= 0.90
                self._vel[team_name][i] = (vx, vz)
                self.physics.set_player_velocity(team_name, i, vx, vz)
                self._stride[team_name][i] += math.hypot(vx, vz) * dt * 2.5

    def _check_woodwork_hit(self):
        if self._post_cd > 0.0 or not self.physics._goal_ids:
            return
        ball_id = self.physics._ball_id
        if ball_id is None:
            return
        contacts = p.getContactPoints(
            bodyA=ball_id, physicsClientId=self.physics.physics_client)
        woodwork = set(self.physics._goal_ids[:6])
        for c in contacts:
            if c[2] in woodwork:
                self._post_cd = 0.35
                self._emit_audio("post")
                return

    # ------------------------------------------------------------------ #
    # physical player-to-player collisions & momentum transfer
    # ------------------------------------------------------------------ #
    def _resolve_player_collisions(self, dt: float):
        min_dist = 2.0 * PLAYER_RADIUS
        coords = []
        for team_name in ("home", "away"):
            for i in range(11):
                if self._sent_off[team_name][i]:
                    continue
                pos = self.physics.get_player_state(team_name, i)["position"]
                coords.append((team_name, i, pos[0], pos[1]))

        n = len(coords)
        for a in range(n):
            ta, ia, xa, za = coords[a]
            for b in range(a + 1, n):
                tb, ib, xb, zb = coords[b]
                dx, dz = xb - xa, zb - za
                d2 = dx * dx + dz * dz
                if d2 < min_dist * min_dist:
                    d = math.sqrt(d2)
                    if d < 1e-4:
                        nx, nz = 1.0, 0.0
                        overlap = min_dist * 0.5 + 0.002
                    else:
                        nx, nz = dx / d, dz / d
                        overlap = (min_dist - d) * 0.5 + 0.002

                    self.physics.shift_player_position(ta, ia, -nx * overlap, -nz * overlap)
                    self.physics.shift_player_position(tb, ib, nx * overlap, nz * overlap)

                    # Momentum transfer if moving toward one another
                    vax, vaz = self._vel[ta][ia]
                    vbx, vbz = self._vel[tb][ib]
                    rel_vn = (vbx - vax) * nx + (vbz - vaz) * nz
                    if rel_vn < 0.0:
                        imp = -0.45 * rel_vn
                        self._vel[ta][ia] = (vax - imp * nx, vaz - imp * nz)
                        self._vel[tb][ib] = (vbx + imp * nx, vbz + imp * nz)
                        self.physics.set_player_velocity(ta, ia, *self._vel[ta][ia])
                        self.physics.set_player_velocity(tb, ib, *self._vel[tb][ib])

    # ------------------------------------------------------------------ #
    # expected goals (xG) & passing-lane occlusion
    # ------------------------------------------------------------------ #
    def _compute_shot_xg(self, team_name: str, shooter_pos: tuple[float, float]) -> float:
        sx, sz = shooter_pos
        opp_x = PITCH_LENGTH if team_name == "home" else 0.0
        opp_team = "away" if team_name == "home" else "home"

        # Goalpost angle subtended from shooter position
        p1 = (opp_x, PITCH_CENTER_Z - GOAL_HALF_W)
        p2 = (opp_x, PITCH_CENTER_Z + GOAL_HALF_W)
        v1 = (p1[0] - sx, p1[1] - sz)
        v2 = (p2[0] - sx, p2[1] - sz)
        m1 = max(0.1, math.hypot(*v1))
        m2 = max(0.1, math.hypot(*v2))
        cos_ang = clamp((v1[0] * v2[0] + v1[1] * v2[1]) / (m1 * m2), -1.0, 1.0)
        goal_angle = math.acos(cos_ang)  # radians (0 .. pi)

        dist = math.hypot(opp_x - sx, PITCH_CENTER_Z - sz)
        # Count defenders inside the shot triangle
        blockers = 0
        for j in range(10):
            if self._sent_off[opp_team][j]:
                continue
            ox, oz = self.physics.get_player_state(opp_team, j)["position"]
            if _point_in_triangle(ox, oz, sx, sz, p1[0], p1[1], p2[0], p2[1]):
                blockers += 1

        gk_pos = self.physics.get_player_state(opp_team, 10)["position"]
        gk_in_cone = _point_in_triangle(
            gk_pos[0], gk_pos[1], sx, sz, p1[0], p1[1], p2[0], p2[1])

        angle_score = clamp(goal_angle / 0.85, 0.04, 1.0)
        dist_score = math.exp(-max(0.0, dist - 5.0) / 14.0)
        traffic_factor = (0.76 ** blockers) * (0.68 if gk_in_cone else 1.0)
        return round(clamp(0.85 * angle_score * dist_score * traffic_factor, 0.01, 0.85), 3)

    def _lane_clearance(self, ax: float, az: float, bx: float, bz: float,
                        opp_team: str) -> float:
        best = 99.0
        for j in range(10):
            if self._sent_off[opp_team][j]:
                continue
            ox, oz = self.physics.get_player_state(opp_team, j)["position"]
            ovx, ovz = self._vel[opp_team][j]
            # Check both current and slightly projected opponent position
            d0 = _point_to_segment_dist(ox, oz, ax, az, bx, bz)
            d1 = _point_to_segment_dist(ox + ovx * 0.25, oz + ovz * 0.25, ax, az, bx, bz)
            best = min(best, d0, d1)
        return best

    # ------------------------------------------------------------------ #
    # set pieces (throw-in, corner, goal kick, free kick, penalty)
    # ------------------------------------------------------------------ #
    def _begin_set_piece(self, kind: str, team_name: str,
                         pos_xz: tuple[float, float], banner: str | None = None):
        self._phase = kind
        self._phase_timer = 0.95 if kind == "PENALTY" else 0.75
        self._restart_team = team_name
        self._restart_pos = pos_xz
        self._carrier = None
        self._last_kicker = None
        self._pending_offside = None
        self._pending_pass = None
        self._pending_shot = None

        if kind == "CORNER":
            self.stats[team_name]["corners"] += 1

        if kind == "GOAL_KICK":
            taker_idx = 10
        elif kind == "PENALTY":
            active = [i for i in range(10) if not self._sent_off[team_name][i]]
            taker_idx = max(
                active or [0],
                key=lambda i: self._player_obj(team_name, i).shooting,
            )
            dir_x = 1.0 if team_name == "home" else -1.0
            opp_team = "away" if team_name == "home" else "home"
            opp_goal_x = PITCH_LENGTH if team_name == "home" else 0.0
            self.physics.set_player_position(
                team_name, taker_idx, (pos_xz[0] - dir_x * 1.4, PITCH_CENTER_Z))
            self.physics.set_player_position(
                opp_team, 10, (opp_goal_x - dir_x * 0.35, PITCH_CENTER_Z))
        else:
            best_idx, best_d = 0, 1e9
            for i in range(10):
                if self._sent_off[team_name][i]:
                    continue
                px, pz = self.physics.get_player_state(team_name, i)["position"]
                d = math.hypot(px - pos_xz[0], pz - pos_xz[1])
                if d < best_d:
                    best_d = d
                    taker_idx = i
        self._set_piece_taker = (team_name, taker_idx)

        self.physics.set_ball_position(pos_xz)
        team_label = self._team_obj(team_name).name.upper()
        self._set_banner(banner or f"{kind.replace('_', ' ')} • {team_label}", 1.7)
        self._emit_audio("whistle")

    def _step_set_piece(self, dt: float):
        self._phase_timer -= dt
        taker_team, taker_idx = self._set_piece_taker
        rx, rz = self._restart_pos
        dir_x = 1.0 if taker_team == "home" else -1.0
        opp_team = "away" if taker_team == "home" else "home"
        opp_goal_x = PITCH_LENGTH if taker_team == "home" else 0.0

        self.physics.set_ball_position((rx, rz))

        for team_name in ("home", "away"):
            for i in range(11):
                if self._sent_off[team_name][i]:
                    self.physics.set_player_velocity(team_name, i, 0.0, 0.0)
                    continue
                cur_pos = self.physics.get_player_state(team_name, i)["position"]
                if (team_name, i) == (taker_team, taker_idx):
                    step_back = 1.1 if self._phase == "PENALTY" else 0.65
                    target = (clamp(rx - dir_x * step_back, 0.3, PITCH_LENGTH - 0.3), rz)
                    self._steer_player(team_name, i, cur_pos, target, 6.2, dt)
                    look_x = opp_goal_x if self._phase in ("PENALTY", "FREE_KICK") else (PITCH_LENGTH / 2.0)
                    look_z = PITCH_CENTER_Z if self._phase in ("PENALTY", "THROW_IN") else rz
                    self._facing[team_name][i] = math.atan2(look_z - rz, look_x - rx)
                elif self._phase == "PENALTY" and team_name == opp_team and i == 10:
                    target = (opp_goal_x - dir_x * 0.35, PITCH_CENTER_Z)
                    self._steer_player(team_name, i, cur_pos, target, 4.0, dt)
                    self._facing[team_name][i] = math.atan2(rz - cur_pos[1], rx - cur_pos[0])
                else:
                    target = self._set_piece_support_target(team_name, i)
                    self._steer_player(team_name, i, cur_pos, target, 5.4, dt)

        if self._phase_timer <= 0.0:
            self._execute_set_piece()

    def _set_piece_support_target(self, team_name: str, idx: int) -> tuple[float, float]:
        if idx == 10:
            own_x = 0.0 if team_name == "home" else PITCH_LENGTH
            dir_x = 1.0 if team_name == "home" else -1.0
            return (own_x + dir_x * 3.0, PITCH_CENTER_Z)

        rx, rz = self._restart_pos
        dir_x = 1.0 if team_name == "home" else -1.0
        pl = self._player_obj(team_name, idx)

        if self._phase == "PENALTY":
            att_dir = 1.0 if self._restart_team == "home" else -1.0
            opp_goal_x = PITCH_LENGTH if self._restart_team == "home" else 0.0
            edge_x = opp_goal_x - att_dir * 18.5
            lane_z = clamp(pl.base_width, 8.0, PITCH_WIDTH - 8.0)
            if math.hypot(edge_x - rx, lane_z - rz) < 10.0:
                edge_x -= att_dir * 4.5
            return (clamp(edge_x, 4.0, PITCH_LENGTH - 4.0), lane_z)

        if self._phase == "CORNER":
            opp_x = PITCH_LENGTH if self._restart_team == "home" else 0.0
            opp_dir = 1.0 if self._restart_team == "home" else -1.0
            if team_name == self._restart_team and pl.role in ("FWD", "MID"):
                tx = opp_x - opp_dir * random.uniform(6.0, 14.0)
                tz = clamp(PITCH_CENTER_Z + (pl.base_width - PITCH_CENTER_Z) * 0.45,
                           18.0, 50.0)
                return (tx, tz)
            if team_name != self._restart_team and pl.role in ("DEF", "MID"):
                tx = opp_x - opp_dir * random.uniform(4.0, 12.0)
                tz = clamp(PITCH_CENTER_Z + (pl.base_width - PITCH_CENTER_Z) * 0.4,
                           20.0, 48.0)
                return (tx, tz)

        base_x = (0.0 if team_name == "home" else PITCH_LENGTH) + dir_x * (
            PITCH_LENGTH * clamp(pl.base_line, 0.15, 0.85))
        tx = clamp(0.65 * base_x + 0.35 * rx, 5.0, PITCH_LENGTH - 5.0)
        tz = clamp(pl.base_width + (rz - PITCH_CENTER_Z) * 0.2, 4.0, PITCH_WIDTH - 4.0)

        d = math.hypot(tx - rx, tz - rz)
        min_d = 9.3 if self._phase == "FREE_KICK" else 8.5
        if team_name != self._restart_team and d < min_d:
            if d < 0.01:
                tx += -dir_x * min_d
            else:
                tx = clamp(rx + (tx - rx) / d * min_d, 2.0, PITCH_LENGTH - 2.0)
                tz = clamp(rz + (tz - rz) / d * min_d, 2.0, PITCH_WIDTH - 2.0)
        return (tx, tz)

    def _execute_set_piece(self):
        team_name, taker_idx = self._set_piece_taker
        rx, rz = self._restart_pos
        dir_x = 1.0 if team_name == "home" else -1.0
        opp_goal_x = PITCH_LENGTH if team_name == "home" else 0.0
        opp_team = "away" if team_name == "home" else "home"

        if self._phase == "PENALTY":
            pl = self._player_obj(team_name, taker_idx)
            aim_z = PITCH_CENTER_Z + random.choice([-1.0, 1.0]) * random.uniform(1.8, 3.0)
            tz = aim_z + random.gauss(0.0, (100.0 - pl.shooting) * 0.018)
            tx = opp_goal_x + dir_x * 1.5
            self.stats[team_name]["shots"] += 1
            self.stats[team_name]["xg"] = round(self.stats[team_name]["xg"] + 0.76, 3)
            self._pending_shot = team_name
            curve = 10.0 if tz < PITCH_CENTER_Z else -10.0
            self._launch_ball_to(rx, rz, tx, tz, random.uniform(26.0, 30.0),
                                 random.uniform(1.2, 2.6), curve_spin=curve)
            self._kick_anim[team_name][taker_idx] = 0.32
            self._last_kicker = (team_name, taker_idx)
            self._last_touch_team = team_name
            self._last_touch_name = pl.name
            self._kick_lockout = 0.35
            self._phase = "PLAY"
            self._emit_audio("kick")
            return

        if self._phase == "FREE_KICK":
            goal_dist = math.hypot(opp_goal_x - rx, PITCH_CENTER_Z - rz)
            if goal_dist < 29.5:
                self._perform_shot(team_name, taker_idx, pressure_dist=9.0, curl=True)
                self._phase = "PLAY"
                return
            self._perform_pass(team_name, taker_idx, pass_role="FWD", check_offside=False)
            self._phase = "PLAY"
            return

        candidates = [i for i in range(10)
                      if i != taker_idx and not self._sent_off[team_name][i]]
        if not candidates:
            candidates = [0]
        if self._phase == "CORNER":
            target = (opp_goal_x - dir_x * 9.5,
                      PITCH_CENTER_Z + random.uniform(-6.0, 6.0))
            loft = 5.6
            speed = 19.5
            curve = 14.0 if rz < PITCH_CENTER_Z else -14.0
        elif self._phase == "GOAL_KICK":
            mids = [i for i in candidates
                    if self._player_obj(team_name, i).role in ("MID", "FWD")]
            rec = random.choice(mids or candidates)
            target = self.physics.get_player_state(team_name, rec)["position"]
            loft = 5.4
            speed = 21.0
            curve = 0.0
        else:  # THROW_IN
            best = min(
                candidates,
                key=lambda i: math.hypot(
                    self.physics.get_player_state(team_name, i)["position"][0] - rx,
                    self.physics.get_player_state(team_name, i)["position"][1] - rz,
                ),
            )
            tx, tz = self.physics.get_player_state(team_name, best)["position"]
            target = (clamp(tx, 3.0, PITCH_LENGTH - 3.0),
                      clamp(tz, 5.0, PITCH_WIDTH - 5.0))
            loft = 3.2
            speed = 13.5
            curve = 0.0

        self._launch_ball_to(rx, rz, target[0], target[1], speed, loft, curve_spin=curve)
        self._kick_anim[team_name][taker_idx] = 0.28
        self._last_kicker = (team_name, taker_idx)
        self._last_touch_team = team_name
        self._last_touch_name = self._player_obj(team_name, taker_idx).name
        self._kick_lockout = 0.30
        self._phase = "PLAY"
        self._emit_audio("kick")

    # ------------------------------------------------------------------ #
    # rules & bounds checks
    # ------------------------------------------------------------------ #
    def _check_rules_and_bounds(self, dt: float):
        ball = self.physics.get_ball_state()
        bx, bz = ball["position"]
        by = ball["height"]

        in_goal_mouth = abs(bz - PITCH_CENTER_Z) < (GOAL_HALF_W - BALL_RADIUS * 0.5)
        under_crossbar = by < GOAL_HEIGHT

        if bx < -BALL_RADIUS:
            if in_goal_mouth and under_crossbar:
                self._trigger_goal("away")
                return
            self._carrier = None
            self._pending_shot = None
            if self._last_touch_team == "away":
                self._begin_set_piece("GOAL_KICK", "home", (5.5, PITCH_CENTER_Z))
            else:
                cz = 1.0 if bz < PITCH_CENTER_Z else PITCH_WIDTH - 1.0
                self._begin_set_piece("CORNER", "away", (1.0, cz))
            return

        if bx > PITCH_LENGTH + BALL_RADIUS:
            if in_goal_mouth and under_crossbar:
                self._trigger_goal("home")
                return
            self._carrier = None
            self._pending_shot = None
            if self._last_touch_team == "home":
                self._begin_set_piece(
                    "GOAL_KICK", "away", (PITCH_LENGTH - 5.5, PITCH_CENTER_Z))
            else:
                cz = 1.0 if bz < PITCH_CENTER_Z else PITCH_WIDTH - 1.0
                self._begin_set_piece("CORNER", "home", (PITCH_LENGTH - 1.0, cz))
            return

        if bz < -BALL_RADIUS:
            restart_team = "away" if self._last_touch_team == "home" else "home"
            self._begin_set_piece(
                "THROW_IN", restart_team,
                (clamp(bx, 1.5, PITCH_LENGTH - 1.5), 0.35),
            )
            return

        if bz > PITCH_WIDTH + BALL_RADIUS:
            restart_team = "away" if self._last_touch_team == "home" else "home"
            self._begin_set_piece(
                "THROW_IN", restart_team,
                (clamp(bx, 1.5, PITCH_LENGTH - 1.5), PITCH_WIDTH - 0.35),
            )
            return

        bspeed = math.hypot(*ball["velocity"])
        if bspeed < 0.35 and by < 0.4:
            close_home = any(
                not self._sent_off["home"][i]
                and math.hypot(self.physics.get_player_state("home", i)["position"][0] - bx,
                               self.physics.get_player_state("home", i)["position"][1] - bz) < 0.9
                for i in range(11)
            )
            close_away = any(
                not self._sent_off["away"][i]
                and math.hypot(self.physics.get_player_state("away", i)["position"][0] - bx,
                               self.physics.get_player_state("away", i)["position"][1] - bz) < 0.9
                for i in range(11)
            )
            if close_home and close_away:
                self._stuck_timer += dt
                if self._stuck_timer > 0.65:
                    self._stuck_timer = 0.0
                    win_team = random.choice(["home", "away"])
                    dir_x = 1.0 if win_team == "home" else -1.0
                    self.physics.kick_ball_3d(
                        (dir_x * 6.5, 1.5, random.uniform(-4.0, 4.0)))
                    self._carrier = None
            else:
                self._stuck_timer = 0.0
        else:
            self._stuck_timer = 0.0

    def _trigger_goal(self, scoring_team: str):
        if self._pending_shot == scoring_team:
            self.stats[scoring_team]["shots_on_target"] += 1
        elif self._pending_shot is None:
            self.stats[scoring_team]["shots"] += 1
            self.stats[scoring_team]["shots_on_target"] += 1
        self._pending_shot = None

        if scoring_team == "home":
            self.home_goals += 1
            self._restart_team = "away"
        else:
            self.away_goals += 1
            self._restart_team = "home"

        team_name = self._team_obj(scoring_team).name.upper()
        scorer = (self._last_touch_name
                  if self._last_touch_team == scoring_team and self._last_touch_name
                  else team_name)
        self._set_banner(f"GOAL! {scorer} ({team_name})", 2.4)
        self._carrier = None
        self._pending_offside = None
        self._pending_pass = None
        self._phase = "GOAL_CELEBRATION"
        self._phase_timer = 1.8
        self._emit_audio("goal")

    # ------------------------------------------------------------------ #
    # geometry-driven tackles, fouls, cards, offsides & GK saves
    # ------------------------------------------------------------------ #
    def _issue_foul(self, fouled_team: str, tackler_team: str, tackler_idx: int,
                    bx: float, bz: float, rel_speed: float, behind_dot: float):
        self.stats[tackler_team]["fouls"] += 1
        opp_own_x = 0.0 if tackler_team == "home" else PITCH_LENGTH
        in_box = (abs(bx - opp_own_x) <= 16.5 and abs(bz - PITCH_CENTER_Z) <= 20.15)

        card_banner = None
        if rel_speed > 5.6 and behind_dot > 0.68:
            self._cards[tackler_team][tackler_idx] += 1
            self.stats[tackler_team]["yellow_cards"] += 1
            pl_name = self._player_obj(tackler_team, tackler_idx).name
            if self._cards[tackler_team][tackler_idx] >= 2 and tackler_idx < 10:
                self._sent_off[tackler_team][tackler_idx] = True
                self.stats[tackler_team]["red_cards"] += 1
                self.physics.set_player_position(
                    tackler_team, tackler_idx,
                    (PITCH_LENGTH / 2.0, -2.0 if tackler_team == "home" else PITCH_WIDTH + 2.0),
                )
                card_banner = f"RED CARD! {pl_name}"
            else:
                card_banner = f"YELLOW CARD! {pl_name}"

        team_lbl = self._team_obj(fouled_team).name.upper()
        if in_box:
            spot_x = 11.0 if tackler_team == "home" else PITCH_LENGTH - 11.0
            banner = f"{card_banner} • PENALTY!" if card_banner else f"PENALTY! • {team_lbl}"
            self._begin_set_piece("PENALTY", fouled_team, (spot_x, PITCH_CENTER_Z), banner=banner)
        else:
            fk_pos = (clamp(bx, 3.0, PITCH_LENGTH - 3.0),
                      clamp(bz, 3.0, PITCH_WIDTH - 3.0))
            banner = f"{card_banner} • FREE KICK" if card_banner else f"FOUL • FREE KICK ({team_lbl})"
            self._begin_set_piece("FREE_KICK", fouled_team, fk_pos, banner=banner)

    def _update_ball_control_and_saves(self, dt: float):
        ball = self.physics.get_ball_state()
        bx, bz = ball["position"]
        by = ball["height"]
        bvx, bvz = ball["velocity"]
        bspeed = math.hypot(bvx, bvz)

        # Goalkeeper save check using reach & predicted shot trajectory
        for gk_team in ("home", "away"):
            gk_pos = self.physics.get_player_state(gk_team, 10)["position"]
            d_gk = math.hypot(gk_pos[0] - bx, gk_pos[1] - bz)
            own_dir = 1.0 if gk_team == "home" else -1.0
            approaching_goal = (bvx * own_dir) < -2.0
            gk_rating = self._player_obj(gk_team, 10).goalkeeping / 100.0
            reach = 1.25 + 0.45 * gk_rating
            if (d_gk < reach and by < 2.55 and approaching_goal
                    and self._tackle_cd[gk_team][10] <= 0.0
                    and (self._last_kicker != (gk_team, 10) or self._kick_lockout <= 0.0)):
                if self._pending_shot and self._pending_shot != gk_team:
                    self.stats[self._pending_shot]["shots_on_target"] += 1
                    self._pending_shot = None

                self._last_touch_team = gk_team
                self._last_touch_name = self._player_obj(gk_team, 10).name
                self._kick_anim[gk_team][10] = 0.25
                self._pending_offside = None
                self._pending_pass = None
                self._gk_dive[gk_team] = clamp((bz - gk_pos[1]) * 1.2, -1.0, 1.0)
                if abs(self._gk_dive[gk_team]) < 0.3:
                    self._gk_dive[gk_team] = 1.0 if bz >= gk_pos[1] else -1.0

                if bspeed > 17.5 and d_gk > 0.75:
                    parry_z = 1.0 if bz >= PITCH_CENTER_Z else -1.0
                    self.physics.kick_ball_3d(
                        (own_dir * 7.5, 2.2, parry_z * random.uniform(6.0, 10.0)))
                    self._carrier = None
                    self._tackle_cd[gk_team][10] = 0.45
                    self._set_banner(f"SAVE! {self._last_touch_name}", 1.1)
                else:
                    self._carrier = (gk_team, 10)
                    self._decision_timer = 0.35
                    self.physics.kick_ball_3d((0.0, 0.0, 0.0))
                    self._set_banner(f"SAVE! {self._last_touch_name}", 1.0)
                self._emit_audio("kick")
                return

        # Dribble & geometry-driven tackle / foul checks
        if self._carrier is not None:
            c_team, c_idx = self._carrier
            c_pos = self.physics.get_player_state(c_team, c_idx)["position"]
            dist = math.hypot(c_pos[0] - bx, c_pos[1] - bz)
            if dist > 1.75 or by > 1.6:
                self._carrier = None
            else:
                opp_team = "away" if c_team == "home" else "home"
                cvx, cvz = self._vel[c_team][c_idx]
                c_face = self._facing[c_team][c_idx]

                for oi in range(11):
                    if self._sent_off[opp_team][oi] or self._tackle_cd[opp_team][oi] > 0.0:
                        continue
                    opos = self.physics.get_player_state(opp_team, oi)["position"]
                    d_opp_ball = math.hypot(opos[0] - bx, opos[1] - bz)
                    d_opp_car = math.hypot(opos[0] - c_pos[0], opos[1] - c_pos[1])
                    if d_opp_ball < 0.88 or d_opp_car < 0.82:
                        ovx, ovz = self._vel[opp_team][oi]
                        o_face = self._facing[opp_team][oi]
                        behind_dot = math.cos(o_face - c_face)
                        rel_speed = math.hypot(ovx - cvx, ovz - cvz)

                        # Geometry foul check: hit carrier from behind before reaching ball
                        if (c_idx < 10 and behind_dot > 0.55
                                and d_opp_car < d_opp_ball + 0.08
                                and rel_speed > 3.2):
                            self._issue_foul(
                                c_team, opp_team, oi, bx, bz, rel_speed, behind_dot)
                            return

                        # Clean tackle check: reaches ball cleanly or beats dribbler on momentum
                        drib_skill = self._player_obj(c_team, c_idx).dribbling
                        opp_pl = self._player_obj(opp_team, oi)
                        clean_ball_reach = d_opp_ball <= d_opp_car + 0.06
                        skill_advantage = (opp_pl.passing - drib_skill) * 0.004
                        win_prob = clamp((0.60 if clean_ball_reach else 0.35) + skill_advantage,
                                         0.18, 0.80)
                        if random.random() < win_prob:
                            self.stats[opp_team]["tackles_won"] += 1
                            self._tackle_cd[c_team][c_idx] = 0.70
                            self._carrier = (opp_team, oi)
                            self._last_touch_team = opp_team
                            self._last_touch_name = opp_pl.name
                            self._decision_timer = 0.20
                            self._kick_anim[opp_team][oi] = 0.20
                            self.physics.kick_ball_3d(
                                (math.cos(o_face) * 5.0, 0.0, math.sin(o_face) * 5.0))
                            self._emit_audio("kick")
                            return
                        else:
                            self._tackle_cd[opp_team][oi] = 0.55

                lead_x = clamp(c_pos[0] + math.cos(c_face) * 0.58, 0.5, PITCH_LENGTH - 0.5)
                lead_z = clamp(c_pos[1] + math.sin(c_face) * 0.58, 0.5, PITCH_WIDTH - 0.5)
                if by < 0.35:
                    nvx = cvx + (lead_x - bx) * 7.5
                    nvz = cvz + (lead_z - bz) * 7.5
                    self.physics.kick_ball_3d((nvx, max(0.0, ball["height_velocity"]), nvz))
                self._last_touch_team = c_team
                self._last_touch_name = self._player_obj(c_team, c_idx).name
                return

        # Loose ball pickup / interception + offside & pass stats
        if by > 1.35:
            return
        best_pick = None
        best_dist = 0.92
        for team_name in ("home", "away"):
            for i in range(11):
                if self._sent_off[team_name][i] or self._tackle_cd[team_name][i] > 0.0:
                    continue
                if self._kick_lockout > 0.0 and self._last_kicker == (team_name, i):
                    continue
                pos = self.physics.get_player_state(team_name, i)["position"]
                d = math.hypot(pos[0] - bx, pos[1] - bz)
                if d < best_dist:
                    best_dist = d
                    best_pick = (team_name, i)

        if best_pick is not None:
            t_name, idx = best_pick
            self._pending_shot = None

            if self._pending_offside is not None:
                off_team, off_idx, off_pos = self._pending_offside
                self._pending_offside = None
                if (t_name, idx) == (off_team, off_idx):
                    self._pending_pass = None
                    self.stats[off_team]["offsides"] += 1
                    def_team = "away" if off_team == "home" else "home"
                    fk_pos = (clamp(off_pos[0], 3.0, PITCH_LENGTH - 3.0),
                              clamp(off_pos[1], 3.0, PITCH_WIDTH - 3.0))
                    def_lbl = self._team_obj(def_team).name.upper()
                    self._begin_set_piece(
                        "FREE_KICK", def_team, fk_pos,
                        banner=f"OFFSIDE! • FREE KICK ({def_lbl})",
                    )
                    return

            if self._pending_pass is not None:
                pass_team, _ = self._pending_pass
                self._pending_pass = None
                if t_name == pass_team:
                    self.stats[pass_team]["passes_completed"] += 1

            if bspeed > 17.0 and idx < 10:
                ppos = self.physics.get_player_state(t_name, idx)["position"]
                ang = math.atan2(bz - ppos[1], bx - ppos[0])
                self.physics.kick_ball_3d(
                    (bvx * 0.35 + math.cos(ang) * 4.0, 0.8, bvz * 0.35 + math.sin(ang) * 4.0))
                self._tackle_cd[t_name][idx] = 0.25
                self._emit_audio("kick")
            else:
                self._carrier = best_pick
                self._decision_timer = 0.15 if idx < 10 else 0.30
            self._last_touch_team = t_name
            self._last_touch_name = self._player_obj(t_name, idx).name

    # ------------------------------------------------------------------ #
    # Continuous MAPPO observations & steering
    # ------------------------------------------------------------------ #
    def get_team_mappo_obs(self, team_name: str) -> np.ndarray:
        """Return (10, 28) canonical observations (+X always attacks goal)."""
        opp_name = "away" if team_name == "home" else "home"
        dir_x = 1.0 if team_name == "home" else -1.0
        ball = self.physics.get_ball_state()
        bx, bz = ball["position"]
        by = ball["height"]
        bvx, bvz = ball["velocity"]

        def canon_x(wx):
            return wx if dir_x > 0 else (PITCH_LENGTH - wx)

        def canon_z(wz):
            return wz if dir_x > 0 else (PITCH_WIDTH - wz)

        cbx, cbz = canon_x(bx), canon_z(bz)
        cbvx, cbvz = bvx * dir_x, bvz * dir_x

        my_goals = self.home_goals if team_name == "home" else self.away_goals
        opp_goals = self.away_goals if team_name == "home" else self.home_goals
        score_diff = clamp((my_goals - opp_goals) / 5.0, -1.0, 1.0)
        team_poss = 1.0 if (self._carrier and self._carrier[0] == team_name) else 0.0

        my_pos = [self.physics.get_player_state(team_name, j)["position"] for j in range(11)]
        opp_pos = [self.physics.get_player_state(opp_name, j)["position"] for j in range(11)]
        opp_xs_sorted = sorted(canon_x(ox) for ox, _ in opp_pos)
        offside_line = opp_xs_sorted[-2]

        ball_dists = sorted(
            (math.hypot(my_pos[j][0] - bx, my_pos[j][1] - bz), j)
            for j in range(10) if not self._sent_off[team_name][j]
        )
        closest_idx = ball_dists[0][1] if ball_dists else 0

        obs_list = []
        for i in range(10):
            pl = self._player_obj(team_name, i)
            px, pz = canon_x(my_pos[i][0]), canon_z(my_pos[i][1])
            pvx, pvz = self._vel[team_name][i][0] * dir_x, self._vel[team_name][i][1] * dir_x
            has_ball = 1.0 if self._carrier == (team_name, i) else 0.0
            is_chaser = 1.0 if i == closest_idx else 0.0
            canon_base_w = pl.base_width if dir_x > 0 else (PITCH_WIDTH - pl.base_width)

            mates = []
            for j in range(10):
                if j == i or self._sent_off[team_name][j]:
                    continue
                mx, mz = canon_x(my_pos[j][0]), canon_z(my_pos[j][1])
                mates.append((math.hypot(mx - px, mz - pz), mx - px, mz - pz))
            mates.sort()
            while len(mates) < 2:
                mates.append((50.0, 0.0, 0.0))

            opps = []
            for j in range(11):
                if self._sent_off[opp_name][j]:
                    continue
                ox, oz = canon_x(opp_pos[j][0]), canon_z(opp_pos[j][1])
                opps.append((math.hypot(ox - px, oz - pz), ox - px, oz - pz))
            opps.sort()
            while len(opps) < 2:
                opps.append((50.0, 0.0, 0.0))

            g_dx = PITCH_LENGTH - px
            g_dz = PITCH_CENTER_Z - pz
            g_dist = math.hypot(g_dx, g_dz)

            vec = [
                px / PITCH_LENGTH,
                pz / PITCH_WIDTH,
                pvx / 8.0,
                pvz / 8.0,
                self._stamina[team_name][i],
                has_ball,
                pl.base_line,
                canon_base_w / PITCH_WIDTH,
                is_chaser,
                team_poss,
                (cbx - px) / PITCH_LENGTH,
                (cbz - pz) / PITCH_WIDTH,
                cbvx / 25.0,
                cbvz / 25.0,
                clamp(by / 5.0, 0.0, 1.0),
                g_dx / PITCH_LENGTH,
                g_dz / PITCH_WIDTH,
                g_dist / PITCH_LENGTH,
                mates[0][1] / PITCH_LENGTH,
                mates[0][2] / PITCH_WIDTH,
                1.0 if mates[0][1] > 0 else 0.0,
                mates[1][1] / PITCH_LENGTH,
                mates[1][2] / PITCH_WIDTH,
                opps[0][1] / PITCH_LENGTH,
                opps[0][2] / PITCH_WIDTH,
                min(opps[0][0], 25.0) / 25.0,
                opps[1][1] / PITCH_LENGTH,
                score_diff + clamp((px - offside_line) / 20.0, -1.0, 1.0) * 0.25,
            ]
            obs_list.append(vec)
        return np.asarray(obs_list, dtype=np.float64)

    def _update_mappo_actions(self, dt: float):
        if not any(self.mappo_policies.values()):
            return
        self._mappo_timer -= dt
        if self._mappo_timer > 0.0:
            return
        self._mappo_timer = 0.10  # 10Hz continuous policy refresh
        for team_name, pol in self.mappo_policies.items():
            if pol is None:
                self._mappo_actions[team_name] = None
                continue
            obs = self.get_team_mappo_obs(team_name)
            mu, _, _, _ = pol.forward_batch(obs)
            self._mappo_actions[team_name] = mu

    def set_mappo_actions(self, team_name: str, actions: np.ndarray):
        """Inject external MAPPO action matrix (10, 6) during training."""
        self._mappo_actions[team_name] = actions

    def _heuristic_outfield_target(self, team_name: str, idx: int, positions: dict,
                                   bx: float, bz: float, bvx: float, bvz: float,
                                   chasers: dict, second_chasers: dict,
                                   in_poss: bool) -> tuple[tuple[float, float], float]:
        own_x = 0.0 if team_name == "home" else PITCH_LENGTH
        opp_x = PITCH_LENGTH if team_name == "home" else 0.0
        dir_x = 1.0 if team_name == "home" else -1.0
        cur_pos = positions[team_name][idx]
        pl = self._player_obj(team_name, idx)
        stam_scale = 0.78 + 0.22 * self._stamina[team_name][idx]
        max_spd = (5.4 + pl.max_speed * 1.45) * stam_scale

        if self._carrier == (team_name, idx):
            return self._dribble_target(team_name, cur_pos, opp_x, dir_x), max_spd * 0.94
        if chasers[team_name] == idx and (
            self._carrier is None or self._carrier[0] != team_name
        ):
            lead_x = clamp(bx + bvx * 0.22, 1.0, PITCH_LENGTH - 1.0)
            lead_z = clamp(bz + bvz * 0.22, 1.0, PITCH_WIDTH - 1.0)
            return (lead_x, lead_z), max_spd
        if not in_poss and second_chasers[team_name] == idx:
            tx = clamp(bx - dir_x * 6.5, 4.0, PITCH_LENGTH - 4.0)
            tz = clamp(bz + (PITCH_CENTER_Z - bz) * 0.3, 4.0, PITCH_WIDTH - 4.0)
            return (tx, tz), max_spd * 0.88
        target = self._tactical_target(
            team_name, idx, pl, cur_pos, positions[team_name],
            bx, bz, own_x, dir_x, in_poss)
        d_target = math.hypot(target[0] - cur_pos[0], target[1] - cur_pos[1])
        return target, max_spd * (0.92 if d_target > 6.0 else 0.72)

    def get_teacher_mappo_actions(self, team_name: str) -> np.ndarray:
        """Compute canonical (10, 6) heuristic teacher actions for imitation."""
        ball = self.physics.get_ball_state()
        bx, bz = ball["position"]
        bvx, bvz = ball["velocity"]
        dir_x = 1.0 if team_name == "home" else -1.0
        opp_x = PITCH_LENGTH if team_name == "home" else 0.0
        opp_team = "away" if team_name == "home" else "home"
        poss_team = self._carrier[0] if self._carrier is not None else self._last_touch_team
        in_poss = (poss_team == team_name)

        positions = {
            t: [self.physics.get_player_state(t, j)["position"] for j in range(11)]
            for t in ("home", "away")
        }
        chasers = {}
        second_chasers = {}
        for t in ("home", "away"):
            dists = sorted(
                (math.hypot(positions[t][j][0] - bx, positions[t][j][1] - bz), j)
                for j in range(10) if not self._sent_off[t][j]
            )
            chasers[t] = dists[0][1] if dists else 0
            second_chasers[t] = dists[1][1] if len(dists) > 1 else chasers[t]

        out = np.zeros((10, 6), dtype=np.float64)
        for i in range(10):
            if self._sent_off[team_name][i]:
                continue
            cur_pos = positions[team_name][i]
            pl = self._player_obj(team_name, i)
            max_spd = (5.4 + pl.max_speed * 1.45) * (0.78 + 0.22 * self._stamina[team_name][i])
            target, speed = self._heuristic_outfield_target(
                team_name, i, positions, bx, bz, bvx, bvz, chasers, second_chasers, in_poss)

            # Residual target = 0 during imitation (0 residual = match heuristic base)
            mx, mz = 0.0, 0.0

            kick_gate = -0.75
            # Default aim points toward opponent goal rather than zero/backward
            gd = max(0.1, math.hypot(opp_x - cur_pos[0], PITCH_CENTER_Z - cur_pos[1]))
            ax = ((opp_x - cur_pos[0]) / gd) * dir_x
            az = ((PITCH_CENTER_Z - cur_pos[1]) / gd) * dir_x
            pwr_act = 0.2

            if self._carrier == (team_name, i):
                goal_dist = math.hypot(opp_x - cur_pos[0], PITCH_CENTER_Z - cur_pos[1])
                nearest_opp = min(
                    math.hypot(positions[opp_team][j][0] - cur_pos[0],
                               positions[opp_team][j][1] - cur_pos[1])
                    for j in range(10) if not self._sent_off[opp_team][j]
                )
                xg = self._compute_shot_xg(team_name, cur_pos)
                if goal_dist < 26.5 and abs(cur_pos[1] - PITCH_CENTER_Z) < 18.0 and xg > 0.04:
                    aim_z = PITCH_CENTER_Z + random.choice([-1.0, 1.0]) * random.uniform(0.8, 2.4)
                    tx, tz = opp_x + dir_x * 1.5, aim_z
                    d = max(0.1, math.hypot(tx - bx, tz - bz))
                    kick_gate = 0.80
                    ax = ((tx - bx) / d) * dir_x
                    az = ((tz - bz) / d) * dir_x
                    spd = clamp(21.5 + pl.shooting * 0.09, 21.0, 29.5)
                    pwr_act = clamp(((spd - 11.0) / 18.0) * 2.0 - 1.0, 0.50, 0.95)
                else:
                    pass_info = self._choose_pass_target(team_name, i)
                    should_pass = False
                    if pass_info is not None:
                        _, (tx, tz) = pass_info
                        prog = (tx - bx) * dir_x
                        clr = self._lane_clearance(bx, bz, tx, tz, opp_team)
                        if nearest_opp < 4.2 or (prog > 12.0 and clr > 3.2 and goal_dist > 30.0):
                            should_pass = True
                    if should_pass:
                        d = max(0.1, math.hypot(tx - bx, tz - bz))
                        kick_gate = 0.65
                        ax = ((tx - bx) / d) * dir_x
                        az = ((tz - bz) / d) * dir_x
                        spd = clamp(10.5 + d * 0.30, 11.0, 22.0)
                        pwr_act = clamp(((spd - 11.0) / 18.0) * 2.0 - 1.0, -0.95, 0.40)

            out[i] = [
                clamp(mx, -0.95, 0.95),
                clamp(mz, -0.95, 0.95),
                kick_gate,
                clamp(ax, -0.95, 0.95),
                clamp(az, -0.95, 0.95),
                pwr_act,
            ]
        return out

    # ------------------------------------------------------------------ #
    # continuous player steering & ballistic goalkeeper AI
    # ------------------------------------------------------------------ #
    def _step_player_ai(self, dt: float):
        ball = self.physics.get_ball_state()
        bx, bz = ball["position"]
        bvx, bvz = ball["velocity"]
        poss_team = self._carrier[0] if self._carrier is not None else self._last_touch_team

        chasers = {}
        second_chasers = {}
        for team_name in ("home", "away"):
            dists = []
            for i in range(10):
                if self._sent_off[team_name][i]:
                    continue
                px, pz = self.physics.get_player_state(team_name, i)["position"]
                dists.append((math.hypot(px - bx, pz - bz), i))
            dists.sort()
            chasers[team_name] = dists[0][1] if dists else 0
            second_chasers[team_name] = dists[1][1] if len(dists) > 1 else chasers[team_name]

        positions = {
            team_name: [self.physics.get_player_state(team_name, i)["position"]
                        for i in range(11)]
            for team_name in ("home", "away")
        }

        for team_name in ("home", "away"):
            own_x = 0.0 if team_name == "home" else PITCH_LENGTH
            opp_x = PITCH_LENGTH if team_name == "home" else 0.0
            dir_x = 1.0 if team_name == "home" else -1.0
            in_poss = (poss_team == team_name)
            mappo_act = self._mappo_actions.get(team_name)

            for i in range(11):
                if self._sent_off[team_name][i]:
                    self.physics.set_player_velocity(team_name, i, 0.0, 0.0)
                    continue
                cur_pos = positions[team_name][i]
                pl = self._player_obj(team_name, i)
                stam_scale = 0.78 + 0.22 * self._stamina[team_name][i]
                max_spd = (5.4 + pl.max_speed * 1.45) * stam_scale

                if i == 10:
                    target, speed = self._gk_target(
                        team_name, cur_pos, bx, bz, own_x, dir_x, max_spd)
                else:
                    base_target, base_speed = self._heuristic_outfield_target(
                        team_name, i, positions, bx, bz, bvx, bvz,
                        chasers, second_chasers, in_poss)
                    if mappo_act is not None:
                        # Residual MAPPO steering around base tactical target
                        rmx = float(clamp(mappo_act[i, 0], -1.0, 1.0)) * dir_x
                        rmz = float(clamp(mappo_act[i, 1], -1.0, 1.0)) * dir_x
                        target = (
                            clamp(base_target[0] + rmx * 3.5, 1.0, PITCH_LENGTH - 1.0),
                            clamp(base_target[1] + rmz * 3.5, 1.5, PITCH_WIDTH - 1.5),
                        )
                        rmag = math.hypot(rmx, rmz)
                        speed = clamp(base_speed + rmag * 0.8, base_speed * 0.75, max_spd)
                    else:
                        target, speed = base_target, base_speed

                self._steer_player(team_name, i, cur_pos, target, speed, dt)

    def _gk_target(self, team_name, cur_pos, bx, bz, own_x, dir_x, max_spd):
        # Ballistic shot prediction when ball approaches own goal
        pred = self.physics.predict_ball_crossing_x(own_x + dir_x * 1.2, max_time=1.35)
        if pred is not None:
            t_arr, pred_y, pred_z = pred
            if abs(pred_z - PITCH_CENTER_Z) < GOAL_HALF_W + 1.8 and pred_y < GOAL_HEIGHT + 1.2:
                gz = clamp(pred_z, PITCH_CENTER_Z - GOAL_HALF_W, PITCH_CENTER_Z + GOAL_HALF_W)
                gx = own_x + dir_x * 1.2
                if t_arr < 0.45 and abs(gz - cur_pos[1]) > 0.6:
                    self._gk_dive[team_name] = clamp((gz - cur_pos[1]) * 0.5, -1.0, 1.0)
                return (gx, gz), max_spd * 1.10

        dist_from_goal = abs(bx - own_x)
        if dist_from_goal < 18.0 and (
            self._carrier is None or self._carrier[0] != team_name
        ):
            gx = own_x + dir_x * clamp(dist_from_goal * 0.32, 1.8, 9.5)
            gz = clamp(PITCH_CENTER_Z + (bz - PITCH_CENTER_Z) * 0.55,
                       PITCH_CENTER_Z - 5.5, PITCH_CENTER_Z + 5.5)
            return (gx, gz), max_spd * 0.95
        gx = own_x + dir_x * clamp(1.8 + dist_from_goal * 0.06, 1.8, 6.5)
        gz = clamp(PITCH_CENTER_Z + (bz - PITCH_CENTER_Z) * 0.36,
                   PITCH_CENTER_Z - 3.6, PITCH_CENTER_Z + 3.6)
        return (gx, gz), max_spd * 0.82

    def _dribble_target(self, team_name, cur_pos, opp_x, dir_x):
        cx, cz = cur_pos
        tx = opp_x - dir_x * 4.0
        tz = PITCH_CENTER_Z + (cz - PITCH_CENTER_Z) * 0.35
        vx = tx - cx
        vz = tz - cz
        norm = max(0.01, math.hypot(vx, vz))
        vx /= norm
        vz /= norm

        opp_team = "away" if team_name == "home" else "home"
        for oi in range(10):
            if self._sent_off[opp_team][oi]:
                continue
            ox, oz = self.physics.get_player_state(opp_team, oi)["position"]
            dx, dz = cx - ox, cz - oz
            d = math.hypot(dx, dz)
            if 0.01 < d < 5.0:
                ahead_dot = (-dx * vx - dz * vz) / d
                if ahead_dot > 0.1:
                    push = (5.0 - d) / 5.0
                    side = 1.0 if (dz * vx - dx * vz) >= 0 else -1.0
                    vx += -vz * side * push * 0.9
                    vz += vx * side * push * 0.9

        return (clamp(cx + vx * 8.0, 2.0, PITCH_LENGTH - 2.0),
                clamp(cz + vz * 8.0, 3.0, PITCH_WIDTH - 3.0))

    def _tactical_target(self, team_name, idx, pl, cur_pos, team_positions,
                         bx, bz, own_x, dir_x, in_poss):
        ball_frac = clamp((bx - own_x) * dir_x / PITCH_LENGTH, 0.05, 0.95)
        is_wide = abs(pl.base_width - PITCH_CENTER_Z) > 18.0
        ment = self.mentality.get(team_name, "balanced")
        ment_shift = {"attacking": 0.08, "defensive": -0.08}.get(ment, 0.0)

        if in_poss:
            if pl.role == "FWD":
                line = clamp(max(pl.base_line, ball_frac + 0.18) + ment_shift, 0.35, 0.93)
            elif pl.role == "MID":
                line = clamp(0.45 * pl.base_line + 0.55 * (ball_frac + 0.04) + ment_shift,
                             0.22, 0.84)
            else:
                overlap = 0.18 if (is_wide and ball_frac > 0.55) else 0.0
                line = clamp(0.55 * pl.base_line + 0.45 * (ball_frac - 0.22) + overlap + ment_shift,
                             0.12, 0.78)
        else:
            if pl.role == "FWD":
                line = clamp(0.45 * pl.base_line + 0.55 * ball_frac + ment_shift, 0.25, 0.78)
            elif pl.role == "MID":
                line = clamp(0.45 * pl.base_line + 0.55 * (ball_frac - 0.08) + ment_shift,
                             0.14, 0.68)
            else:
                line = clamp(0.55 * pl.base_line + 0.45 * (ball_frac - 0.26) + ment_shift,
                             0.07, 0.50)

        tx = own_x + dir_x * (PITCH_LENGTH * line)
        tz = pl.base_width + (bz - PITCH_CENTER_Z) * 0.26

        for j in range(10):
            if j == idx or self._sent_off[team_name][j]:
                continue
            mx, mz = team_positions[j]
            d = math.hypot(tx - mx, tz - mz)
            if 0.01 < d < 7.0:
                scale = (7.0 - d) / 7.0
                tx += (tx - mx) / d * scale * 2.2
                tz += (tz - mz) / d * scale * 2.2

        return (clamp(tx, 2.0, PITCH_LENGTH - 2.0),
                clamp(tz, 3.0, PITCH_WIDTH - 3.0))

    def _steer_player(self, team_name: str, idx: int, cur_pos: tuple[float, float],
                      target: tuple[float, float], max_speed: float, dt: float):
        dx = target[0] - cur_pos[0]
        dz = target[1] - cur_pos[1]
        dist = math.hypot(dx, dz)

        if dist < 0.25 or max_speed <= 0.01:
            des_vx, des_vz = 0.0, 0.0
        else:
            ramp = min(1.0, dist / 1.5)
            spd = max_speed * ramp
            des_vx = dx / dist * spd
            des_vz = dz / dist * spd

        cur_vx, cur_vz = self._vel[team_name][idx]
        blend = min(1.0, dt * 8.0)
        vx = cur_vx + (des_vx - cur_vx) * blend
        vz = cur_vz + (des_vz - cur_vz) * blend

        self._vel[team_name][idx] = (vx, vz)
        self.physics.set_player_velocity(team_name, idx, vx, vz)

        speed = math.hypot(vx, vz)
        if speed > 5.8:
            self._stamina[team_name][idx] = max(
                0.25, self._stamina[team_name][idx] - dt * 0.012)
        else:
            self._stamina[team_name][idx] = min(
                1.0, self._stamina[team_name][idx] + dt * 0.008)

        self._stride[team_name][idx] += speed * dt * 2.6
        if speed > 0.35:
            self._facing[team_name][idx] = _angle_lerp(
                self._facing[team_name][idx], math.atan2(vz, vx), dt * 10.0)
        elif idx == 10:
            bx, bz = self.physics.get_ball_state()["position"]
            self._facing[team_name][idx] = _angle_lerp(
                self._facing[team_name][idx],
                math.atan2(bz - cur_pos[1], bx - cur_pos[0]),
                dt * 8.0,
            )

    # ------------------------------------------------------------------ #
    # carrier decisions (MAPPO / legacy RL / occlusion-aware heuristic)
    # ------------------------------------------------------------------ #
    def _resolve_carrier_decision(self, dt: float):
        if self._carrier is None:
            return
        self._decision_timer -= dt
        if self._decision_timer > 0.0:
            return

        c_team, c_idx = self._carrier
        c_pos = self.physics.get_player_state(c_team, c_idx)["position"]
        opp_x = PITCH_LENGTH if c_team == "home" else 0.0
        goal_dist = math.hypot(opp_x - c_pos[0], PITCH_CENTER_Z - c_pos[1])
        opp_team = "away" if c_team == "home" else "home"

        nearest_opp = min(
            math.hypot(
                self.physics.get_player_state(opp_team, j)["position"][0] - c_pos[0],
                self.physics.get_player_state(opp_team, j)["position"][1] - c_pos[1],
            )
            for j in range(10) if not self._sent_off[opp_team][j]
        )

        if c_idx == 10:
            self._perform_pass(c_team, c_idx, pass_role=random.choice(["DEF", "MID"]),
                               check_offside=False)
            return

        # Continuous MAPPO carrier kick execution
        mappo_act = self._mappo_actions.get(c_team)
        if mappo_act is not None and c_idx < 10:
            kick_gate = float(mappo_act[c_idx, 2])
            if kick_gate > 0.05:
                dir_x = 1.0 if c_team == "home" else -1.0
                ax = float(mappo_act[c_idx, 3]) * dir_x
                az = float(mappo_act[c_idx, 4]) * dir_x
                pwr = clamp((float(mappo_act[c_idx, 5]) + 1.0) * 0.5, 0.15, 1.0)
                if math.hypot(ax, az) < 0.1:
                    ax, az = dir_x, 0.0
                ball = self.physics.get_ball_state()
                bx, bz = ball["position"]
                tx = bx + ax * 28.0
                tz = bz + az * 28.0
                speed = 11.0 + pwr * 18.0
                is_shot = (goal_dist < 28.0 and (ax * dir_x) > 0.35 and pwr > 0.42)
                if is_shot:
                    loft = 1.4 + pwr * 2.4
                    curve = clamp(az * 8.0, -10.0, 10.0) if goal_dist > 15.0 else 0.0
                    self.stats[c_team]["shots"] += 1
                    self.stats[c_team]["xg"] = round(
                        self.stats[c_team]["xg"] + self._compute_shot_xg(c_team, c_pos), 3)
                    self._pending_shot = c_team
                else:
                    loft = 0.35 if pwr < 0.45 else (0.6 + (pwr - 0.45) * 4.0)
                    curve = 0.0
                    self.stats[c_team]["passes_attempted"] += 1
                    self._pending_pass = (c_team, c_idx)
                self._launch_ball_to(bx, bz, tx, tz, speed, loft, curve_spin=curve)
                self._facing[c_team][c_idx] = math.atan2(az, ax)
                self._kick_anim[c_team][c_idx] = 0.28
                self._carrier = None
                self._last_kicker = (c_team, c_idx)
                self._last_touch_team = c_team
                self._last_touch_name = self._player_obj(c_team, c_idx).name
                self._kick_lockout = 0.25
                self._emit_audio("kick")
                return
            self._decision_timer = 0.15
            return

        # Legacy 12-dim discrete RL policy
        if self.rl_agent is not None and c_team == self.rl_team:
            obs = self._obs_for_rl()
            probs, _, *_ = self.rl_agent.forward(obs)
            action = int(np.argmax(probs))
            if action == ACTION_SHOOT and goal_dist < 38.0:
                self._perform_shot(c_team, c_idx, nearest_opp, curl=True)
                return
            if action in (ACTION_PASS_FWD, ACTION_PASS_MID, ACTION_PASS_BACK, ACTION_HOLD):
                role = {
                    ACTION_PASS_FWD: "FWD",
                    ACTION_PASS_MID: "MID",
                    ACTION_PASS_BACK: "DEF",
                    ACTION_HOLD: "MID",
                }[action]
                self._perform_pass(c_team, c_idx, pass_role=role)
                return
            self._decision_timer = 0.35
            return

        # Occlusion-aware heuristic decisions
        if goal_dist < 26.0 and abs(c_pos[1] - PITCH_CENTER_Z) < 18.0:
            xg = self._compute_shot_xg(c_team, c_pos)
            shoot_p = clamp(0.25 + xg * 1.4, 0.25, 0.85)
            if random.random() < shoot_p:
                self._perform_shot(c_team, c_idx, nearest_opp, curl=(goal_dist > 15.0))
                return

        pass_p = 0.72 if nearest_opp < 4.5 else 0.35
        if random.random() < pass_p:
            self._perform_pass(c_team, c_idx, pass_role=None)
            return

        self._decision_timer = 0.32

    def _perform_shot(self, team_name: str, idx: int, pressure_dist: float,
                      curl: bool = False):
        pl = self._player_obj(team_name, idx)
        ball = self.physics.get_ball_state()
        bx, bz = ball["position"]
        spos = self.physics.get_player_state(team_name, idx)["position"]
        opp_x = PITCH_LENGTH if team_name == "home" else 0.0

        self.stats[team_name]["shots"] += 1
        self.stats[team_name]["xg"] = round(
            self.stats[team_name]["xg"] + self._compute_shot_xg(team_name, spos), 3)
        self._pending_shot = team_name

        aim_z = PITCH_CENTER_Z + random.choice([-1.0, 1.0]) * random.uniform(1.2, 2.9)
        jitter = (100.0 - pl.shooting) * 0.03 + clamp(4.0 - pressure_dist, 0.0, 4.0) * 0.5
        tx = opp_x + (1.0 if team_name == "home" else -1.0) * 1.5
        tz = aim_z + random.gauss(0.0, jitter * 0.65)

        dist = math.hypot(tx - bx, tz - bz)
        speed = clamp(21.0 + pl.shooting * 0.09 + random.uniform(-1.0, 2.0), 20.0, 31.0)
        loft = clamp(1.8 + dist * 0.09 + random.uniform(-0.5, 1.4), 1.2, 5.2)
        curve = (12.0 if bz < PITCH_CENTER_Z else -12.0) if curl else 0.0

        self._launch_ball_to(bx, bz, tx, tz, speed, loft, curve_spin=curve)
        self._facing[team_name][idx] = math.atan2(tz - bz, tx - bx)
        self._kick_anim[team_name][idx] = 0.30
        self._carrier = None
        self._last_kicker = (team_name, idx)
        self._last_touch_team = team_name
        self._last_touch_name = pl.name
        self._pending_offside = None
        self._pending_pass = None
        self._kick_lockout = 0.25
        self._emit_audio("kick")

    def _choose_pass_target(self, team_name: str, idx: int, pass_role=None):
        ball = self.physics.get_ball_state()
        bx, bz = ball["position"]
        dir_x = 1.0 if team_name == "home" else -1.0
        opp_team = "away" if team_name == "home" else "home"

        candidates = [j for j in range(10)
                      if j != idx and not self._sent_off[team_name][j]]
        if not candidates:
            return None
        if pass_role:
            role_cands = [j for j in candidates
                          if self._player_obj(team_name, j).role == pass_role]
            if role_cands:
                candidates = role_cands

        best_j = candidates[0]
        best_target = self.physics.get_player_state(team_name, best_j)["position"]
        best_score = -1e9
        for j in candidates:
            rx, rz = self.physics.get_player_state(team_name, j)["position"]
            rvx, rvz = self._vel[team_name][j]
            d = math.hypot(rx - bx, rz - bz)
            if d < 3.0:
                continue
            travel = min(1.2, d / 16.0)
            # Evaluate both feet target and through-ball channel target
            j_role = self._player_obj(team_name, j).role
            options = [(rx + rvx * travel * 0.7, rz + rvz * travel * 0.7)]
            if j_role in ("FWD", "MID") and (rx - bx) * dir_x > 2.0:
                options.append((
                    clamp(rx + dir_x * 6.0 + rvx * travel * 0.8, 3.0, PITCH_LENGTH - 3.0),
                    clamp(rz + rvz * travel * 0.8, 4.0, PITCH_WIDTH - 4.0),
                ))

            for cand_x, cand_z in options:
                lane_clr = self._lane_clearance(bx, bz, cand_x, cand_z, opp_team)
                occ_pen = -18.0 if lane_clr < 1.6 else (-6.0 if lane_clr < 2.8 else 0.0)
                opp_near = min(
                    math.hypot(
                        self.physics.get_player_state(opp_team, o)["position"][0] - cand_x,
                        self.physics.get_player_state(opp_team, o)["position"][1] - cand_z,
                    )
                    for o in range(10) if not self._sent_off[opp_team][o]
                )
                progress = (cand_x - bx) * dir_x
                score = (progress * 0.45 + min(opp_near, 10.0) * 1.2
                         - abs(d - 18.0) * 0.30 + occ_pen)
                if score > best_score:
                    best_score = score
                    best_j = j
                    best_target = (cand_x, cand_z)
        return best_j, best_target

    def _perform_pass(self, team_name: str, idx: int, pass_role=None,
                      check_offside: bool = True):
        pl = self._player_obj(team_name, idx)
        ball = self.physics.get_ball_state()
        bx, bz = ball["position"]
        dir_x = 1.0 if team_name == "home" else -1.0
        opp_team = "away" if team_name == "home" else "home"

        picked = self._choose_pass_target(team_name, idx, pass_role=pass_role)
        if picked is None:
            return
        best_j, best_target = picked

        rx, rz = self.physics.get_player_state(team_name, best_j)["position"]
        self._pending_offside = None
        if check_offside:
            opp_xs = sorted(
                self.physics.get_player_state(opp_team, o)["position"][0] * dir_x
                for o in range(11) if not self._sent_off[opp_team][o]
            )
            if len(opp_xs) >= 2:
                second_last_opp = opp_xs[-2]
                in_opp_half = (rx - PITCH_LENGTH / 2.0) * dir_x > 0.5
                ahead_of_ball = (rx - bx) * dir_x > 0.5
                past_def_line = (rx * dir_x) > (second_last_opp + 0.4)
                if in_opp_half and ahead_of_ball and past_def_line:
                    self._pending_offside = (team_name, best_j, (rx, rz))

        d = math.hypot(best_target[0] - bx, best_target[1] - bz)
        speed = clamp(10.5 + d * 0.32, 11.0, 23.0)
        err = (100.0 - pl.passing) * 0.022
        tx = clamp(best_target[0] + random.gauss(0.0, err), 2.0, PITCH_LENGTH - 2.0)
        tz = clamp(best_target[1] + random.gauss(0.0, err), 2.5, PITCH_WIDTH - 2.5)

        loft = 0.4 if d < 18.0 else clamp((d - 14.0) * 0.16, 1.0, 4.6)
        curve = (8.0 if bz < tz else -8.0) if d > 20.0 else 0.0

        self.stats[team_name]["passes_attempted"] += 1
        self._pending_pass = (team_name, best_j)
        self._pending_shot = None

        self._launch_ball_to(bx, bz, tx, tz, speed, loft, curve_spin=curve)
        self._facing[team_name][idx] = math.atan2(tz - bz, tx - bx)
        self._kick_anim[team_name][idx] = 0.25
        self._carrier = None
        self._last_kicker = (team_name, idx)
        self._last_touch_team = team_name
        self._last_touch_name = pl.name
        self._kick_lockout = 0.25
        self._emit_audio("kick")

    def _launch_ball_to(self, bx: float, bz: float, tx: float, tz: float,
                        horiz_speed: float, loft_vy: float, curve_spin: float = 0.0):
        dx = tx - bx
        dz = tz - bz
        norm = max(0.01, math.hypot(dx, dz))
        vx = dx / norm * horiz_speed
        vz = dz / norm * horiz_speed
        # Roll spin + Magnus side-spin (omega_y)
        spin = (-vz * 0.8, curve_spin, vx * 0.8)
        self.physics.kick_ball_3d((vx, loft_vy, vz), spin)

    # ------------------------------------------------------------------ #
    # legacy 12-dim RL observation
    # ------------------------------------------------------------------ #
    def _obs_for_rl(self):
        team_name = self.rl_team
        opp_name = "away" if team_name == "home" else "home"
        ball = self.physics.get_ball_state()
        bx, bz = ball["position"]
        attack_goal_x = PITCH_LENGTH if team_name == "home" else 0.0

        if self._carrier is not None and self._carrier[0] == team_name:
            carrier = self._player_obj(team_name, self._carrier[1])
        else:
            carrier = self._player_obj(team_name, 8)

        progress = (bx if attack_goal_x > PITCH_LENGTH / 2.0
                    else PITCH_LENGTH - bx) / PITCH_LENGTH

        opp_dist = min(
            min(
                math.hypot(
                    self.physics.get_player_state(opp_name, j)["position"][0] - bx,
                    self.physics.get_player_state(opp_name, j)["position"][1] - bz,
                )
                for j in range(11) if not self._sent_off[opp_name][j]
            ),
            20.0,
        ) / 20.0

        ahead = 0.0
        for i in range(10):
            px, _ = self.physics.get_player_state(team_name, i)["position"]
            if attack_goal_x > PITCH_LENGTH / 2.0:
                ahead += 1.0 if px > bx else 0.0
            else:
                ahead += 1.0 if px < bx else 0.0
        ahead /= 10.0

        my_goals = self.home_goals if team_name == "home" else self.away_goals
        opp_goals = self.away_goals if team_name == "home" else self.home_goals
        score_diff = clamp((my_goals - opp_goals) / 5.0, -1.0, 1.0)
        in_poss = 1.0 if (self._carrier and self._carrier[0] == team_name) else 0.0

        return np.array([
            bx / PITCH_LENGTH,
            bz / PITCH_WIDTH,
            progress,
            carrier.shooting / 100.0,
            carrier.passing / 100.0,
            carrier.dribbling / 100.0,
            math.hypot(bx - attack_goal_x, bz - PITCH_CENTER_Z) / PITCH_LENGTH,
            opp_dist,
            ahead,
            score_diff,
            in_poss,
            min(self.minute / 90.0, 1.0),
        ], dtype=np.float64)

    # ------------------------------------------------------------------ #
    # renderer state snapshot
    # ------------------------------------------------------------------ #
    def get_render_states(self):
        states = self.physics.get_all_states()
        for team_name in ("home", "away"):
            for i, pstate in enumerate(states["players"][team_name]):
                vx, vz = self._vel[team_name][i]
                pstate["facing"] = self._facing[team_name][i]
                pstate["speed"] = math.hypot(vx, vz)
                pstate["stride"] = self._stride[team_name][i]
                pstate["kick"] = self._kick_anim[team_name][i]
                pstate["is_gk"] = (i == 10)
                pstate["has_ball"] = (self._carrier == (team_name, i))
                pstate["stamina"] = self._stamina[team_name][i]
                pstate["sent_off"] = self._sent_off[team_name][i]
                pstate["cards"] = self._cards[team_name][i]
                if i == 10:
                    pstate["dive"] = self._gk_dive[team_name]
        states["carrier_name"] = (
            self._player_obj(*self._carrier).name if self._carrier is not None else ""
        )
        states["carrier_team"] = self._carrier[0] if self._carrier is not None else ""
        return states

    def disconnect(self):
        self.physics.disconnect()
