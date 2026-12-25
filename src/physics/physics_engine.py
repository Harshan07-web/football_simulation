"""3D physics engine for football simulation using PyBullet.

The simulation runs in PyBullet DIRECT mode (headless). A separate
OpenGL renderer reads body positions for display.

Design
------
* The pitch is a static horizontal plane at y = 0.
* Each player is a kinematic capsule controlled by setting its base
  linear velocity each step (RL policy picks target velocity /
  direction).
* The ball is a dynamic sphere with restitution and friction so it
  rolls, bounces and can be kicked.
* A kick applies an impulse to the ball at the kicker's position.
* Off-ball players can collide with the ball (deflections/blocks).

Units: metres, kilograms, seconds.
"""

from __future__ import annotations

import math
import pybullet as p

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

PITCH_LENGTH = 105.0   # metres (x axis)
PITCH_WIDTH = 68.0     # metres (z axis)
PLAYER_RADIUS = 0.35   # capsule radius
PLAYER_HEIGHT = 1.8    # capsule height
BALL_RADIUS = 0.14     # metres (visible high-bounce football)
BALL_MASS = 0.43       # kg
PLAYER_MASS = 75.0     # kg
GRAVITY = -9.81

GOAL_WIDTH = 7.32      # metres (z axis centered at 34.0)
GOAL_HEIGHT = 2.44     # metres (y axis)
GOAL_DEPTH = 2.0       # metres behind goal line
POST_RADIUS = 0.08     # metres

# Collision filter groups
GROUP_PITCH = 1
GROUP_PLAYER = 2
GROUP_BALL = 4
GROUP_GOAL = 8

# PyBullet capsules default to Z-up; rotate -90 deg around X to stand along +Y.
_UPRIGHT_QUAT = p.getQuaternionFromEuler([-math.pi / 2.0, 0.0, 0.0])
_CAPSULE_CYLINDER_HEIGHT = max(0.01, PLAYER_HEIGHT - 2.0 * PLAYER_RADIUS)


class PhysicsEngine:
    """PyBullet-backed physics simulation for one football match."""

    def __init__(self, gravity: float = GRAVITY, timestep: float = 1.0 / 60.0):
        self.timestep = timestep
        self.physics_client = p.connect(p.DIRECT)
        p.setGravity(0, gravity, 0, physicsClientId=self.physics_client)
        p.setTimeStep(timestep, physicsClientId=self.physics_client)
        p.setRealTimeSimulation(0, physicsClientId=self.physics_client)

        self._plane_id = None
        self._goal_ids = []
        self._player_ids = {}   # team -> list of body ids
        self._ball_id = None
        self._player_bodies = {}  # body_id -> (team, index)
        self._step_count = 0

    # ------------------------------------------------------------------ #
    # world setup
    # ------------------------------------------------------------------ #
    def reset(self):
        p.resetSimulation(physicsClientId=self.physics_client)
        p.setGravity(0, GRAVITY, 0, physicsClientId=self.physics_client)
        p.setTimeStep(self.timestep, physicsClientId=self.physics_client)

        self._step_count = 0
        self._goal_ids = []
        self._player_ids = {}
        self._player_bodies = {}

        # static pitch plane (x-z plane at y=0)
        col_shape = p.createCollisionShape(
            p.GEOM_PLANE, planeNormal=[0, 1, 0],
            physicsClientId=self.physics_client)
        self._plane_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_shape,
            physicsClientId=self.physics_client,
        )
        p.changeDynamics(
            self._plane_id, -1,
            lateralFriction=0.45,
            rollingFriction=0.015,
            spinningFriction=0.01,
            restitution=0.55,
            physicsClientId=self.physics_client,
        )
        p.setCollisionFilterGroupMask(
            self._plane_id, -1, GROUP_PITCH, GROUP_PLAYER | GROUP_BALL,
            physicsClientId=self.physics_client,
        )

        self._build_goal_colliders()

        # the ball
        ball_col = p.createCollisionShape(
            p.GEOM_SPHERE, radius=BALL_RADIUS,
            physicsClientId=self.physics_client)
        self._ball_id = p.createMultiBody(
            baseMass=BALL_MASS,
            baseCollisionShapeIndex=ball_col,
            basePosition=[PITCH_LENGTH / 2, BALL_RADIUS, PITCH_WIDTH / 2],
            physicsClientId=self.physics_client,
        )
        p.changeDynamics(
            self._ball_id, -1,
            lateralFriction=0.35,
            rollingFriction=0.018,
            spinningFriction=0.01,
            restitution=0.62,
            linearDamping=0.08,
            angularDamping=0.15,
            activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING,
            physicsClientId=self.physics_client,
        )
        p.setCollisionFilterGroupMask(
            self._ball_id, -1, GROUP_BALL,
            GROUP_PITCH | GROUP_PLAYER | GROUP_GOAL,
            physicsClientId=self.physics_client,
        )

    def _add_static_box(self, center_xyz, half_extents_xyz, restitution=0.75):
        col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=half_extents_xyz,
            physicsClientId=self.physics_client)
        bid = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            basePosition=center_xyz,
            physicsClientId=self.physics_client,
        )
        p.changeDynamics(
            bid, -1,
            restitution=restitution,
            lateralFriction=0.4,
            physicsClientId=self.physics_client,
        )
        p.setCollisionFilterGroupMask(
            bid, -1, GROUP_GOAL, GROUP_BALL,
            physicsClientId=self.physics_client,
        )
        self._goal_ids.append(bid)

    def _build_goal_colliders(self):
        """Add physical goalposts, crossbars, and soft net walls at both ends."""
        z_center = PITCH_WIDTH / 2.0
        half_w = GOAL_WIDTH / 2.0
        z1 = z_center - half_w
        z2 = z_center + half_w

        for gx, outward in ((0.0, -1.0), (PITCH_LENGTH, 1.0)):
            # Left and right goalposts
            self._add_static_box(
                [gx, GOAL_HEIGHT / 2.0, z1],
                [POST_RADIUS, GOAL_HEIGHT / 2.0, POST_RADIUS],
                restitution=0.80,
            )
            self._add_static_box(
                [gx, GOAL_HEIGHT / 2.0, z2],
                [POST_RADIUS, GOAL_HEIGHT / 2.0, POST_RADIUS],
                restitution=0.80,
            )
            # Crossbar
            self._add_static_box(
                [gx, GOAL_HEIGHT + POST_RADIUS, z_center],
                [POST_RADIUS, POST_RADIUS, half_w + POST_RADIUS],
                restitution=0.80,
            )
            # Soft back & side & top net walls behind goal line
            back_x = gx + outward * GOAL_DEPTH
            mid_x = gx + outward * (GOAL_DEPTH / 2.0)
            self._add_static_box(
                [back_x, GOAL_HEIGHT / 2.0, z_center],
                [0.08, GOAL_HEIGHT / 2.0, half_w],
                restitution=0.10,
            )
            self._add_static_box(
                [mid_x, GOAL_HEIGHT / 2.0, z1],
                [GOAL_DEPTH / 2.0, GOAL_HEIGHT / 2.0, 0.08],
                restitution=0.10,
            )
            self._add_static_box(
                [mid_x, GOAL_HEIGHT / 2.0, z2],
                [GOAL_DEPTH / 2.0, GOAL_HEIGHT / 2.0, 0.08],
                restitution=0.10,
            )
            self._add_static_box(
                [mid_x, GOAL_HEIGHT, z_center],
                [GOAL_DEPTH / 2.0, 0.08, half_w],
                restitution=0.10,
            )

    def add_player(self, team: str, index: int, position: tuple):
        """Add a kinematic player capsule to the simulation."""
        col_shape = p.createCollisionShape(
            p.GEOM_CAPSULE, radius=PLAYER_RADIUS,
            height=_CAPSULE_CYLINDER_HEIGHT,
            physicsClientId=self.physics_client)
        body_id = p.createMultiBody(
            baseMass=0,  # kinematic
            baseCollisionShapeIndex=col_shape,
            basePosition=[position[0], PLAYER_HEIGHT / 2, position[1]],
            baseOrientation=_UPRIGHT_QUAT,
            physicsClientId=self.physics_client,
        )
        p.changeDynamics(
            body_id, -1,
            lateralFriction=0.8,
            rollingFriction=0.0,
            activationState=p.ACTIVATION_STATE_DISABLE_SLEEPING,
            physicsClientId=self.physics_client,
        )
        p.setCollisionFilterGroupMask(
            body_id, -1, GROUP_PLAYER,
            GROUP_BALL,
            physicsClientId=self.physics_client,
        )
        self._player_ids.setdefault(team, []).append(body_id)
        self._player_bodies[body_id] = (team, index)
        return body_id

    def set_ball_position(self, position: tuple):
        """Teleport the ball (used for kick-offs / restarts)."""
        p.resetBasePositionAndOrientation(
            self._ball_id,
            [position[0], BALL_RADIUS, position[1]],
            [0, 0, 0, 1],
            physicsClientId=self.physics_client,
        )
        p.resetBaseVelocity(
            self._ball_id,
            [0, 0, 0],
            [0, 0, 0],
            physicsClientId=self.physics_client,
        )

    def set_player_position(self, team: str, index: int, position: tuple):
        """Teleport a player (used for formation placement / kick-off)."""
        body_id = self._player_ids[team][index]
        p.resetBasePositionAndOrientation(
            body_id,
            [position[0], PLAYER_HEIGHT / 2, position[1]],
            _UPRIGHT_QUAT,
            physicsClientId=self.physics_client,
        )
        p.resetBaseVelocity(body_id, [0, 0, 0], [0, 0, 0],
                            physicsClientId=self.physics_client)

    # ------------------------------------------------------------------ #
    # control
    # ------------------------------------------------------------------ #
    def set_player_velocity(self, team: str, index: int,
                            velocity_x: float, velocity_z: float):
        """Set a player's target horizontal velocity (kinematic control)."""
        body_id = self._player_ids[team][index]
        speed = math.hypot(velocity_x, velocity_z)
        max_speed = 8.5
        if speed > max_speed:
            velocity_x *= max_speed / speed
            velocity_z *= max_speed / speed
        p.resetBaseVelocity(
            body_id,
            [velocity_x, 0, velocity_z],
            [0, 0, 0],
            physicsClientId=self.physics_client,
        )

    def shift_player_position(self, team: str, index: int,
                              dx: float, dz: float):
        """Nudge a player horizontally while preserving velocity."""
        body_id = self._player_ids[team][index]
        pos, orn = p.getBasePositionAndOrientation(
            body_id, physicsClientId=self.physics_client)
        lin_vel, ang_vel = p.getBaseVelocity(
            body_id, physicsClientId=self.physics_client)
        nx = max(0.0, min(PITCH_LENGTH, pos[0] + dx))
        nz = max(0.0, min(PITCH_WIDTH, pos[2] + dz))
        p.resetBasePositionAndOrientation(
            body_id, [nx, pos[1], nz], orn,
            physicsClientId=self.physics_client,
        )
        p.resetBaseVelocity(
            body_id, lin_vel, ang_vel,
            physicsClientId=self.physics_client,
        )

    def kick_ball(self, kicker_body_id: int, direction_xz: tuple,
                  force: float):
        """Apply an impulse to the ball from a kicker.

        ``direction_xz`` is a 2D vector in pitch space; ``force``
        is in N·s (impulse magnitude).
        """
        if self._ball_id is None:
            return
        dx, dz = direction_xz
        mag = math.hypot(dx, dz)
        if mag <= 0.0:
            return
        dx /= mag
        dz /= mag
        dv = force / BALL_MASS
        lin_vel, ang_vel = p.getBaseVelocity(
            self._ball_id, physicsClientId=self.physics_client)
        p.resetBaseVelocity(
            self._ball_id,
            [lin_vel[0] + dx * dv, lin_vel[1], lin_vel[2] + dz * dv],
            ang_vel,
            physicsClientId=self.physics_client,
        )

    def kick_ball_3d(self, velocity_xyz: tuple, angular_xyz: tuple = (0.0, 0.0, 0.0)):
        """Set the ball's 3D launch velocity (for passes, shots, throw-ins)."""
        if self._ball_id is None:
            return
        p.resetBaseVelocity(
            self._ball_id,
            list(velocity_xyz),
            list(angular_xyz),
            physicsClientId=self.physics_client,
        )

    def set_ball_height_and_position(self, x: float, y: float, z: float,
                                     vel_xyz: tuple = (0.0, 0.0, 0.0)):
        """Place the ball at an explicit 3D point with velocity."""
        p.resetBasePositionAndOrientation(
            self._ball_id,
            [x, max(BALL_RADIUS, y), z],
            [0, 0, 0, 1],
            physicsClientId=self.physics_client,
        )
        p.resetBaseVelocity(
            self._ball_id,
            list(vel_xyz),
            [0, 0, 0],
            physicsClientId=self.physics_client,
        )

    def get_ball_player_contacts(self):
        """Return list of (team, index) tuples currently touching the ball."""
        if self._ball_id is None:
            return []
        contacts = p.getContactPoints(
            bodyA=self._ball_id, physicsClientId=self.physics_client)
        hits = []
        for c in contacts:
            other_id = c[2]
            if other_id in self._player_bodies:
                hits.append(self._player_bodies[other_id])
        return hits

    def _apply_aerodynamics(self):
        """Apply quadratic air drag and spin-induced Magnus force to the ball."""
        if self._ball_id is None:
            return
        pos, _ = p.getBasePositionAndOrientation(
            self._ball_id, physicsClientId=self.physics_client)
        lin_vel, ang_vel = p.getBaseVelocity(
            self._ball_id, physicsClientId=self.physics_client)
        vx, vy, vz = lin_vel
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        if speed < 0.5:
            return

        # Quadratic air drag
        k_drag = 0.0085
        fd_x = -k_drag * speed * vx
        fd_y = -k_drag * speed * vy
        fd_z = -k_drag * speed * vz

        # Magnus curve/dip: F_m = k_m * (omega x v)
        wx, wy, wz = ang_vel
        k_mag = 0.0085
        fm_x = k_mag * (wy * vz - wz * vy)
        fm_y = k_mag * (wz * vx - wx * vz)
        fm_z = k_mag * (wx * vy - wy * vx)

        # Clamp Magnus magnitude for numerical stability
        mag_m = math.sqrt(fm_x * fm_x + fm_y * fm_y + fm_z * fm_z)
        if mag_m > 12.0:
            s = 12.0 / mag_m
            fm_x *= s
            fm_y *= s
            fm_z *= s

        p.applyExternalForce(
            self._ball_id, -1,
            [fd_x + fm_x, fd_y + fm_y, fd_z + fm_z],
            list(pos),
            p.WORLD_FRAME,
            physicsClientId=self.physics_client,
        )

    def predict_ball_crossing_x(self, target_x: float, max_time: float = 1.4):
        """Predict (t, y, z) where the ball crosses target_x under gravity + drag."""
        pos, _ = p.getBasePositionAndOrientation(
            self._ball_id, physicsClientId=self.physics_client)
        lin_vel, ang_vel = p.getBaseVelocity(
            self._ball_id, physicsClientId=self.physics_client)
        x, y, z = pos
        vx, vy, vz = lin_vel
        wx, wy, wz = ang_vel
        if abs(vx) < 0.5:
            return None
        if (target_x - x) * vx <= 0.0:
            return None

        dt = 1.0 / 60.0
        t = 0.0
        k_drag = 0.0085 / BALL_MASS
        k_mag = 0.0085 / BALL_MASS
        while t < max_time:
            spd = math.sqrt(vx * vx + vy * vy + vz * vz)
            ax = -k_drag * spd * vx + k_mag * (wy * vz - wz * vy)
            ay = GRAVITY - k_drag * spd * vy + k_mag * (wz * vx - wx * vz)
            az = -k_drag * spd * vz + k_mag * (wx * vy - wy * vx)
            nx = x + vx * dt
            ny = y + vy * dt
            nz = z + vz * dt
            if ny < BALL_RADIUS:
                ny = BALL_RADIUS
                vy = abs(vy) * 0.55
            else:
                vy += ay * dt
            vx += ax * dt
            vz += az * dt
            t += dt
            if (x <= target_x <= nx) or (nx <= target_x <= x):
                return (t, ny, nz)
            x, y, z = nx, ny, nz
        return None

    # ------------------------------------------------------------------ #
    # step / readback
    # ------------------------------------------------------------------ #
    def step(self):
        """Advance the physics simulation by one timestep."""
        self._apply_aerodynamics()
        p.stepSimulation(physicsClientId=self.physics_client)
        self._step_count += 1

    def get_ball_state(self):
        """Return (position_xz, velocity_xz, height, orientation)."""
        pos, orn = p.getBasePositionAndOrientation(
            self._ball_id, physicsClientId=self.physics_client)
        lin_vel, ang_vel = p.getBaseVelocity(
            self._ball_id, physicsClientId=self.physics_client)
        return {
            "position": (pos[0], pos[2]),
            "height": pos[1],
            "velocity": (lin_vel[0], lin_vel[2]),
            "height_velocity": lin_vel[1],
            "orientation": orn,
            "angular_velocity": ang_vel,
        }

    def get_player_state(self, team: str, index: int):
        """Return (position_xz, velocity_xz) for a player."""
        body_id = self._player_ids[team][index]
        pos, _ = p.getBasePositionAndOrientation(
            body_id, physicsClientId=self.physics_client)
        lin_vel, _ = p.getBaseVelocity(
            body_id, physicsClientId=self.physics_client)
        return {
            "position": (pos[0], pos[2]),
            "velocity": (lin_vel[0], lin_vel[2]),
        }

    def get_all_states(self):
        """Snapshot every body for the renderer."""
        states = {"ball": self.get_ball_state(), "players": {}}
        for team, ids in self._player_ids.items():
            states["players"][team] = [
                self.get_player_state(team, i) for i in range(len(ids))
            ]
        return states

    def disconnect(self):
        if p.isConnected(self.physics_client):
            p.disconnect(physicsClientId=self.physics_client)


def build_world(home_team, away_team):
    """Create a PhysicsEngine and populate it with both teams' players
    at their current match_sim positions."""
    engine = PhysicsEngine()
    engine.reset()

    for team_name, team in (("home", home_team), ("away", away_team)):
        for i, player in enumerate(team.players):
            engine.add_player(team_name, i, player.position)
        engine.add_player(team_name, len(team.players),
                          team.goalkeeper.position)

    engine.set_ball_position((52.5, 34.0))
    return engine
