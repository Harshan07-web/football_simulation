"""Pure 3D rendering layer using PyOpenGL + pygame.

Reads physics state from a PhysicsEngine and draws it. Never mutates
simulation state.
"""

from __future__ import annotations

import math
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

from physics.physics_engine import (
    PITCH_LENGTH, PITCH_WIDTH, PLAYER_RADIUS, PLAYER_HEIGHT,
    BALL_RADIUS,
)

GRASS = (0.18, 0.55, 0.18)
LINE_WHITE = (0.9, 0.9, 0.9)
HOME_COLOR = (0.15, 0.45, 0.95)
AWAY_COLOR = (0.9, 0.9, 0.9)
BALL_COLOR = (0.95, 0.85, 0.15)
SHADOW_COLOR = (0.0, 0.0, 0.0, 0.25)


def _draw_cylinder(radius, height, slices=16):
    quad = gluNewQuadric()
    gluCylinder(quad, radius, radius, height, slices, 1)
    gluDisk(quad, 0, radius, slices, 1)
    glPushMatrix()
    glTranslatef(0, 0, height)
    gluDisk(quad, 0, radius, slices, 1)
    glPopMatrix()
    gluDeleteQuadric(quad)


def _draw_sphere(radius, slices=16, stacks=12):
    quad = gluNewQuadric()
    gluSphere(quad, radius, slices, stacks)
    gluDeleteQuadric(quad)


def _draw_capsule(radius, height, slices=16):
    _draw_cylinder(radius, height, slices)
    glPushMatrix()
    glTranslatef(0, 0, height)
    _draw_sphere(radius, slices, 6)
    glPopMatrix()


class Renderer3D:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.screen = None
        self.clock = None
        self.cam_pos = [52.5, 18.0, -35.0]
        self.cam_yaw = -90.0
        self.cam_pitch = -25.0
        self.cam_follow = True
        self.cam_distance = 22.0
        self.cam_height = 16.0
        self._prev_states = None
        self._curr_states = None
        self._alpha = 1.0
        self.font = None
        self.paused = False
        self._hud_score = (0, 0)
        self._hud_minute = 0

    def init(self):
        pygame.init()
        pygame.display.set_mode((self.width, self.height),
                                DOUBLEBUF | OPENGL)
        pygame.display.set_caption("Football Simulation 3D")
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

        glLightfv(GL_LIGHT0, GL_POSITION, [50.0, 40.0, -30.0, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.9, 0.9, 0.9, 1.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.3, 0.3, 0.3, 1.0])
        glEnable(GL_NORMALIZE)
        glShadeModel(GL_SMOOTH)

        self._setup_projection()
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 18)

    def _setup_projection(self):
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(60.0, self.width / self.height, 0.5, 200.0)
        glMatrixMode(GL_MODELVIEW)

    def shutdown(self):
        pygame.mouse.set_visible(True)
        pygame.event.set_grab(False)
        pygame.quit()

    def _apply_camera(self):
        glLoadIdentity()
        if self.cam_follow and self._curr_states is not None:
            bx, bz = self._curr_states["ball"]["position"]
            bh = self._curr_states["ball"]["height"]
            yaw = math.radians(self.cam_yaw)
            cx = bx - math.cos(yaw) * self.cam_distance
            cz = bz - math.sin(yaw) * self.cam_distance
            cy = bh + self.cam_height
            gluLookAt(cx, cy, cz,
                      bx, bh + 1.0, bz,
                      0, 1, 0)
        else:
            yaw = math.radians(self.cam_yaw)
            pitch = math.radians(self.cam_pitch)
            cx, cy, cz = self.cam_pos
            dx = math.cos(pitch) * math.cos(yaw)
            dy = math.sin(pitch)
            dz = math.cos(pitch) * math.sin(yaw)
            gluLookAt(cx, cy, cz,
                      cx + dx, cy + dy, cz + dz,
                      0, 1, 0)

    def _handle_camera_input(self, dt):
        keys = pygame.key.get_pressed()
        speed = 12.0 * dt
        yaw = math.radians(self.cam_yaw)
        forward = [math.cos(yaw), 0, math.sin(yaw)]
        right = [math.sin(yaw), 0, -math.cos(yaw)]
        move = [0.0, 0.0, 0.0]
        if keys[K_w]:
            move[0] += forward[0] * speed
            move[2] += forward[2] * speed
        if keys[K_s]:
            move[0] -= forward[0] * speed
            move[2] -= forward[2] * speed
        if keys[K_a]:
            move[0] -= right[0] * speed
            move[2] -= right[2] * speed
        if keys[K_d]:
            move[0] += right[0] * speed
            move[2] += right[2] * speed
        if keys[K_q]:
            self.cam_pos[1] += speed
        if keys[K_e]:
            self.cam_pos[1] -= speed
        self.cam_pos[0] += move[0]
        self.cam_pos[2] += move[2]

    def _draw_pitch(self):
        glDisable(GL_LIGHTING)
        glColor3f(*GRASS)
        glBegin(GL_QUADS)
        glNormal3f(0, 1, 0)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 0, PITCH_WIDTH)
        glVertex3f(PITCH_LENGTH, 0, PITCH_WIDTH)
        glVertex3f(PITCH_LENGTH, 0, 0)
        glEnd()

        glColor3f(*LINE_WHITE)
        glLineWidth(2.5)
        glBegin(GL_LINES)
        for x1, z1, x2, z2 in [
            (0, 0, PITCH_LENGTH, 0),
            (0, PITCH_WIDTH, PITCH_LENGTH, PITCH_WIDTH),
            (0, 0, 0, PITCH_WIDTH),
            (PITCH_LENGTH, 0, PITCH_LENGTH, PITCH_WIDTH),
            (PITCH_LENGTH / 2, 0, PITCH_LENGTH / 2, PITCH_WIDTH),
        ]:
            glVertex3f(x1, 0.02, z1)
            glVertex3f(x2, 0.02, z2)
        cx, cz = PITCH_LENGTH / 2, PITCH_WIDTH / 2
        r = 9.15
        for i in range(32):
            a1 = 2 * math.pi * i / 32
            a2 = 2 * math.pi * (i + 1) / 32
            glVertex3f(cx + r * math.cos(a1), 0.02, cz + r * math.sin(a1))
            glVertex3f(cx + r * math.cos(a2), 0.02, cz + r * math.sin(a2))
        box_l = 16.5
        box_w = 40.3
        glVertex3f(0, 0.02, (PITCH_WIDTH - box_w) / 2)
        glVertex3f(box_l, 0.02, (PITCH_WIDTH - box_w) / 2)
        glVertex3f(box_l, 0.02, (PITCH_WIDTH + box_w) / 2)
        glVertex3f(0, 0.02, (PITCH_WIDTH + box_w) / 2)
        glVertex3f(PITCH_LENGTH, 0.02, (PITCH_WIDTH - box_w) / 2)
        glVertex3f(PITCH_LENGTH - box_l, 0.02, (PITCH_WIDTH - box_w) / 2)
        glVertex3f(PITCH_LENGTH - box_l, 0.02, (PITCH_WIDTH + box_w) / 2)
        glVertex3f(PITCH_LENGTH, 0.02, (PITCH_WIDTH + box_w) / 2)
        glEnd()
        glLineWidth(1.0)
        glEnable(GL_LIGHTING)

    def _draw_player(self, position_xz, color):
        x, z = position_xz
        glPushMatrix()
        glTranslatef(x, PLAYER_HEIGHT / 2, z)
        glColor3f(*color)
        _draw_capsule(PLAYER_RADIUS, PLAYER_HEIGHT)
        glPopMatrix()

    def _draw_ball(self, position_xz, height):
        x, z = position_xz
        glPushMatrix()
        glTranslatef(x, height, z)
        glColor3f(*BALL_COLOR)
        _draw_sphere(BALL_RADIUS, 16, 12)
        glPopMatrix()

    def _draw_shadow(self, position_xz, height, radius):
        x, z = position_xz
        alpha = max(0.0, 1.0 - height / 6.0)
        if alpha <= 0:
            return
        glDisable(GL_LIGHTING)
        glColor4f(*SHADOW_COLOR[:3], SHADOW_COLOR[3] * alpha)
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(x, 0.01, z)
        slices = 12
        for i in range(slices + 1):
            a = 2 * math.pi * i / slices
            glVertex3f(x + radius * math.cos(a), 0.01,
                       z + radius * math.sin(a))
        glEnd()
        glEnable(GL_LIGHTING)

    def draw(self, physics_engine, minute, score):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self._apply_camera()
        self._draw_pitch()

        states = physics_engine.get_all_states()
        alpha = self._alpha
        prev = self._prev_states
        curr = self._curr_states

        def interp(a, b, f):
            if a is None:
                return b
            return (a[0] + (b[0] - a[0]) * f,
                    a[1] + (b[1] - a[1]) * f)

        for team_name in ("home", "away"):
            team_players = curr.get("players", {}).get(team_name, [])
            prev_players = (prev.get("players", {}).get(team_name, [])
                            if prev else [])
            color = HOME_COLOR if team_name == "home" else AWAY_COLOR
            for i, cur in enumerate(team_players):
                prev_p = prev_players[i] if i < len(prev_players) else cur
                pos = interp(prev_p["position"], cur["position"], alpha)
                self._draw_player(pos, color)
                self._draw_shadow(pos, 0.0, PLAYER_RADIUS)

        cur_ball = curr["ball"]
        prev_ball = prev["ball"] if prev else cur_ball
        pos = interp(prev_ball["position"], cur_ball["position"], alpha)
        h = prev_ball["height"] + (cur_ball["height"] - prev_ball["height"]) * alpha
        self._draw_ball(pos, h)
        self._draw_shadow(pos, h, BALL_RADIUS * 2)

        self._hud_score = score
        self._hud_minute = minute

    def draw_hud_overlay(self):
        """Draw the score / minute / pause HUD on top of the OpenGL
        frame. Rendered directly each frame so it always shows."""
        if self.font is None:
            return
        lines = []
        if self.paused:
            lines.append("PAUSED")
        lines.append(f"{self._hud_score[0]} - {self._hud_score[1]}")
        lines.append(f"{self._hud_minute:02d}'")
        y = 20
        for line in lines:
            img = self.font.render(line, True, (255, 255, 255))
            self.screen.blit(img, (20, y))
            y += 30

    def set_states(self, prev_states, curr_states, alpha):
        self._prev_states = prev_states
        self._curr_states = curr_states
        self._alpha = alpha
