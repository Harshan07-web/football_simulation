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
BALL_RADIUS = 0.11     # metres (size 5 football ~0.22m diameter)
BALL_MASS = 0.43       # kg
PLAYER_MASS = 75.0     # kg
GRAVITY = -9.81

# Collision filter groups
GROUP_PITCH = 1
GROUP_PLAYER = 2
GROUP_BALL = 4


class PhysicsEngine:
    """PyBullet-backed physics simulation for one football match."""

    def __init__(self, gravity: float = GRAVITY, timestep: float = 1.0 / 60.0):
        self.timestep = timestep
        self.physics_client = p.connect(p.DIRECT)
        p.setGravity(0, gravity, 0, physicsClientId=self.physics_client)
        p.setTimeStep(timestep, physicsClientId=self.physics_client)
        p.setRealTimeSimulation(0, physicsClientId=self.physics_client)

        self._plane_id = None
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
        self._player_ids = {}
        self._player_bodies = {}

        # static pitch plane (x-z plane at y=0)
        col_shape = p.createCollisionShape(
            p.GEOM_PLANE, physicsClientId=self.physics_client)
        self._plane_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_shape,
            physicsClientId=self.physics_client,
        )
        p.changeDynamics(
            self._plane_id, -1,
            lateralFriction=0.6,
            rollingFriction=0.02,
            spinningFriction=0.01,
            restitution=0.1,
            physicsClientId=self.physics_client,
        )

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
            lateralFriction=0.5,
            rollingFriction=0.02,
            spinningFriction=0.01,
            restitution=0.45,
            linearDamping=0.05,
            angularDamping=0.1,
            physicsClientId=self.physics_client,
        )

    def add_player(self, team: str, index: int, position: tuple):
        """Add a kinematic player capsule to the simulation."""
        col_shape = p.createCollisionShape(
            p.GEOM_CAPSULE, radius=PLAYER_RADIUS, height=PLAYER_HEIGHT,
            physicsClientId=self.physics_client)
        body_id = p.createMultiBody(
            baseMass=0,  # kinematic
            baseCollisionShapeIndex=col_shape,
            basePosition=[position[0], PLAYER_HEIGHT / 2, position[1]],
            physicsClientId=self.physics_client,
        )
        p.changeDynamics(
            body_id, -1,
            lateralFriction=0.8,
            rollingFriction=0.0,
            physicsClientId=self.physics_client,
        )
        p.setCollisionFilterGroupMask(
            body_id, -1, GROUP_PLAYER, GROUP_PITCH | GROUP_BALL,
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
            [0, 0, 0, 1],
            physicsClientId=self.physics_client,
        )
        p.resetBaseVelocity(body_id, [0, 0, 0], [0, 0, 0],
                            physicsClientId=self.physics_client)

    # ------------------------------------------------------------------ #
    # control
    # ------------------------------------------------------------------ #
    def set_player_velocity(self, team: str, index: int,
                            velocity_x: float, velocity_z: float):
        """Set a player's target horizontal velocity (kinematic control).

        The RL policy outputs a desired velocity vector; we apply it
        directly each physics step so the player moves smoothly.
        """
        body_id = self._player_ids[team][index]
        speed = math.hypot(velocity_x, velocity_z)
        max_speed = 7.0
        if speed > max_speed:
            velocity_x *= max_speed / speed
            velocity_z *= max_speed / speed
        p.resetBaseVelocity(
            body_id,
            [velocity_x, 0, velocity_z],
            [0, 0, 0],
            physicsClientId=self.physics_client,
        )

    def kick_ball(self, kicker_body_id: int, direction_xz: tuple,
                  force: float):
        """Apply an impulse to the ball from a kicker.

        ``direction_xz`` is a 2D unit vector in pitch space; ``force``
        is in N·s (impulse magnitude).
        """
        if self._ball_id is None:
            return
        ball_pos, _ = p.getBasePositionAndOrientation(
            self._ball_id, physicsClientId=self.physics_client)
        impulse = [direction_xz[0] * force, 0.0, direction_xz[1] * force]
        p.applyExternalImpulse(
            self._ball_id, -1, impulse,
            ball_pos,
            physicsClientId=self.physics_client,
        )

    # ------------------------------------------------------------------ #
    # step / readback
    # ------------------------------------------------------------------ #
    def step(self):
        """Advance the physics simulation by one timestep."""
        p.stepSimulation(physicsClientId=self.physics_client)
        self._step_count += 1

    def get_ball_state(self):
        """Return (position_xz, velocity_xz, height)."""
        pos, _ = p.getBasePositionAndOrientation(
            self._ball_id, physicsClientId=self.physics_client)
        lin_vel, _ = p.getBaseVelocity(
            self._ball_id, physicsClientId=self.physics_client)
        return {
            "position": (pos[0], pos[2]),
            "height": pos[1],
            "velocity": (lin_vel[0], lin_vel[2]),
            "height_velocity": lin_vel[1],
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
