"""3D rendering layer using PyOpenGL + pygame.

Renders a stadium pitch with mowed stripes, 3D goals and nets,
articulated running/kicking humanoid players, a high-visibility rolling
football, fixed broadcast camera presets, and an OpenGL HUD overlay.
Reads simulation state only; never mutates physics state.
"""

from __future__ import annotations

import math
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

from physics.physics_engine import (
    PITCH_LENGTH, PITCH_WIDTH, PLAYER_HEIGHT,
    BALL_RADIUS, GOAL_WIDTH, GOAL_HEIGHT, GOAL_DEPTH,
)

VISUAL_BALL_RADIUS = max(BALL_RADIUS, 0.28)

SKY_COLOR = (0.06, 0.10, 0.18, 1.0)
TURF_DARK = (0.14, 0.47, 0.17)
TURF_LIGHT = (0.17, 0.54, 0.20)
APRON_GREEN = (0.09, 0.29, 0.11)
LINE_WHITE = (0.94, 0.95, 0.96)
AD_BOARD_BG = (0.10, 0.13, 0.20)
AD_BOARD_TRIM = (0.22, 0.35, 0.58)

# Team & kit palettes
HOME_JERSEY = (0.10, 0.32, 0.78)
HOME_STRIPE = (0.62, 0.10, 0.24)
HOME_SHORTS = (0.08, 0.18, 0.45)

AWAY_JERSEY = (0.95, 0.95, 0.97)
AWAY_STRIPE = (0.78, 0.66, 0.24)
AWAY_SHORTS = (0.90, 0.90, 0.93)

GK_HOME_JERSEY = (0.95, 0.46, 0.08)
GK_AWAY_JERSEY = (0.06, 0.68, 0.44)
GK_SHORTS = (0.12, 0.13, 0.16)

SKIN_TONE = (0.86, 0.68, 0.54)
HAIR_DARK = (0.14, 0.10, 0.08)
BOOT_DARK = (0.10, 0.10, 0.12)

BALL_WHITE = (0.98, 0.98, 0.99)
BALL_PANEL = (0.12, 0.13, 0.16)

CAMERA_MODES = [
    ("1", "Broadcast Wide"),
    ("2", "Full Pitch Fixed"),
    ("3", "Broadcast Zoom"),
    ("4", "Top-Down Tactical"),
]


class Renderer3D:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.screen = None
        self.clock = None

        # Fixed broadcast camera state (0..3)
        self.camera_mode = 0
        self._cam_focus_x = PITCH_LENGTH / 2.0
        self._cam_focus_z = PITCH_WIDTH / 2.0

        self._prev_states = None
        self._curr_states = None
        self._alpha = 1.0

        self.font = None
        self.banner_font = None
        self.hint_font = None

        self.paused = False
        self.finished = False
        self.replay_active = False
        self.scrub_active = False
        self.show_stats = False
        self.muted = False
        self._hud_score = (0, 0)
        self._hud_seconds = 0.0
        self._hud_carrier = ""
        self._hud_banner = ""
        self._hud_banner_active = False
        self._hud_stats = None
        self._hud_formations = ("4-4-2", "4-4-2")

        self._quadric = None
        self._pitch_list = None
        self._hud_tex = None
        self._hud_key = None
        self._hud_size = (0, 0)
        self._banner_tex = None
        self._banner_key = None
        self._banner_size = (0, 0)
        self._hint_tex = None
        self._hint_key = None
        self._hint_size = (0, 0)
        self._stats_tex = None
        self._stats_key = None
        self._stats_size = (0, 0)
        self._map_tex = None
        self._map_size = (188, 122)

    def init(self):
        pygame.init()
        self.screen = pygame.display.set_mode(
            (self.width, self.height), DOUBLEBUF | OPENGL)
        pygame.display.set_caption("Football Simulation 3D")
        pygame.mouse.set_visible(True)
        pygame.event.set_grab(False)

        glClearColor(*SKY_COLOR)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

        # Main stadium overhead floodlight + soft fill light
        glLightfv(GL_LIGHT0, GL_POSITION, [52.5, 55.0, 50.0, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.95, 0.95, 0.92, 1.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.38, 0.38, 0.40, 1.0])
        glLightfv(GL_LIGHT1, GL_POSITION, [52.5, 35.0, -30.0, 1.0])
        glLightfv(GL_LIGHT1, GL_DIFFUSE, [0.35, 0.38, 0.45, 1.0])

        glEnable(GL_NORMALIZE)
        glShadeModel(GL_SMOOTH)

        glEnable(GL_FOG)
        glFogi(GL_FOG_MODE, GL_LINEAR)
        glFogfv(GL_FOG_COLOR, SKY_COLOR)
        glFogf(GL_FOG_START, 105.0)
        glFogf(GL_FOG_END, 220.0)

        self._quadric = gluNewQuadric()
        self._setup_projection()
        self._compile_pitch_list()

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 20, bold=True)
        self.banner_font = pygame.font.SysFont("arial", 24, bold=True)
        self.hint_font = pygame.font.SysFont("arial", 15)

    def _setup_projection(self):
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(46.0, self.width / self.height, 0.5, 260.0)
        glMatrixMode(GL_MODELVIEW)

    def shutdown(self):
        for attr in ("_hud_tex", "_banner_tex", "_hint_tex", "_stats_tex", "_map_tex"):
            tex = getattr(self, attr, None)
            if tex is not None:
                glDeleteTextures([tex])
                setattr(self, attr, None)
        if self._pitch_list is not None:
            glDeleteLists(self._pitch_list, 1)
            self._pitch_list = None
        if self._quadric is not None:
            gluDeleteQuadric(self._quadric)
            self._quadric = None
        pygame.mouse.set_visible(True)
        pygame.event.set_grab(False)
        pygame.quit()

    def cycle_camera(self):
        self.camera_mode = (self.camera_mode + 1) % len(CAMERA_MODES)

    def set_camera_mode(self, idx: int):
        if 0 <= idx < len(CAMERA_MODES):
            self.camera_mode = idx

    def update_camera(self, dt: float):
        """Smoothly damp fixed-angle camera tracking (zero erratic mouse spin)."""
        if self._curr_states is None:
            return
        bx, bz = self._curr_states["ball"]["position"]
        rate = min(1.0, dt * 4.5)
        self._cam_focus_x += (bx - self._cam_focus_x) * rate
        self._cam_focus_z += (bz - self._cam_focus_z) * rate

    def _apply_camera(self):
        glLoadIdentity()
        mode = self.camera_mode
        if mode == 0:
            # Broadcast Wide: fixed elevation & angle, gentle clamped pan on X
            cx = 52.5 + (self._cam_focus_x - 52.5) * 0.42
            gluLookAt(cx, 31.0, 91.0,
                      cx, 0.5, 34.0,
                      0, 1, 0)
        elif mode == 1:
            # Full Pitch Fixed: completely stationary view of the whole field
            gluLookAt(52.5, 43.0, 105.0,
                      52.5, 0.0, 34.0,
                      0, 1, 0)
        elif mode == 2:
            # Broadcast Zoom: closer fixed angle tracking the play
            cx = max(24.0, min(81.0, self._cam_focus_x))
            tz = 34.0 + (self._cam_focus_z - 34.0) * 0.35
            gluLookAt(cx, 17.5, tz + 36.0,
                      cx, 0.8, tz,
                      0, 1, 0)
        else:
            # Top-Down Tactical: overhead bird's-eye fixed view
            gluLookAt(52.5, 92.0, 34.05,
                      52.5, 0.0, 34.0,
                      0, 0, -1)

    # ------------------------------------------------------------------ #
    # static pitch + stadium display list
    # ------------------------------------------------------------------ #
    def _compile_pitch_list(self):
        self._pitch_list = glGenLists(1)
        glNewList(self._pitch_list, GL_COMPILE)

        glDisable(GL_LIGHTING)

        # Outer apron grass
        glColor3f(*APRON_GREEN)
        glBegin(GL_QUADS)
        glNormal3f(0, 1, 0)
        glVertex3f(-12.0, -0.02, -12.0)
        glVertex3f(-12.0, -0.02, PITCH_WIDTH + 12.0)
        glVertex3f(PITCH_LENGTH + 12.0, -0.02, PITCH_WIDTH + 12.0)
        glVertex3f(PITCH_LENGTH + 12.0, -0.02, -12.0)
        glEnd()

        # Mowed grass stripes (18 bands across pitch length)
        stripes = 18
        sw = PITCH_LENGTH / stripes
        glBegin(GL_QUADS)
        glNormal3f(0, 1, 0)
        for s in range(stripes):
            x0 = s * sw
            x1 = x0 + sw
            glColor3f(*(TURF_DARK if s % 2 == 0 else TURF_LIGHT))
            glVertex3f(x0, 0.0, 0.0)
            glVertex3f(x0, 0.0, PITCH_WIDTH)
            glVertex3f(x1, 0.0, PITCH_WIDTH)
            glVertex3f(x1, 0.0, 0.0)
        glEnd()

        # Perimeter stadium ad boards & tiered stands + corner floodlights
        self._draw_perimeter_boards()
        self._draw_stadium_stands()

        # White pitch lines
        glColor3f(*LINE_WHITE)
        glLineWidth(2.4)
        y = 0.025
        glBegin(GL_LINES)
        # Outer boundary & halfway line
        for x1, z1, x2, z2 in [
            (0, 0, PITCH_LENGTH, 0),
            (0, PITCH_WIDTH, PITCH_LENGTH, PITCH_WIDTH),
            (0, 0, 0, PITCH_WIDTH),
            (PITCH_LENGTH, 0, PITCH_LENGTH, PITCH_WIDTH),
            (PITCH_LENGTH / 2, 0, PITCH_LENGTH / 2, PITCH_WIDTH),
        ]:
            glVertex3f(x1, y, z1)
            glVertex3f(x2, y, z2)

        # Center circle
        cx, cz = PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0
        r = 9.15
        for i in range(48):
            a1 = 2.0 * math.pi * i / 48
            a2 = 2.0 * math.pi * (i + 1) / 48
            glVertex3f(cx + r * math.cos(a1), y, cz + r * math.sin(a1))
            glVertex3f(cx + r * math.cos(a2), y, cz + r * math.sin(a2))

        # 18-yard penalty boxes & 6-yard goal boxes
        for side_x, inward in ((0.0, 1.0), (PITCH_LENGTH, -1.0)):
            for bl, bw in ((16.5, 40.3), (5.5, 18.32)):
                bx = side_x + inward * bl
                z0 = (PITCH_WIDTH - bw) / 2.0
                z1 = (PITCH_WIDTH + bw) / 2.0
                glVertex3f(side_x, y, z0); glVertex3f(bx, y, z0)
                glVertex3f(bx, y, z0);     glVertex3f(bx, y, z1)
                glVertex3f(bx, y, z1);     glVertex3f(side_x, y, z1)

            # Penalty arc ("D") outside the 18-yard box
            spot_x = side_x + inward * 11.0
            box_edge_x = side_x + inward * 16.5
            # cos(alpha) = (16.5 - 11.0) / 9.15 = 5.5 / 9.15
            max_ang = math.acos(5.5 / 9.15)
            segs = 20
            for i in range(segs):
                a1 = -max_ang + 2.0 * max_ang * i / segs
                a2 = -max_ang + 2.0 * max_ang * (i + 1) / segs
                x1 = spot_x + inward * 9.15 * math.cos(a1)
                z1 = cz + 9.15 * math.sin(a1)
                x2 = spot_x + inward * 9.15 * math.cos(a2)
                z2 = cz + 9.15 * math.sin(a2)
                if (x1 - box_edge_x) * inward >= -0.01:
                    glVertex3f(x1, y, z1)
                    glVertex3f(x2, y, z2)

        # Corner arcs (radius 1.0m)
        corners = [
            (0.0, 0.0, 0.0, math.pi / 2.0),
            (0.0, PITCH_WIDTH, -math.pi / 2.0, 0.0),
            (PITCH_LENGTH, 0.0, math.pi / 2.0, math.pi),
            (PITCH_LENGTH, PITCH_WIDTH, math.pi, 1.5 * math.pi),
        ]
        for ccx, ccz, a_start, a_end in corners:
            for i in range(10):
                a1 = a_start + (a_end - a_start) * i / 10
                a2 = a_start + (a_end - a_start) * (i + 1) / 10
                glVertex3f(ccx + math.cos(a1), y, ccz + math.sin(a1))
                glVertex3f(ccx + math.cos(a2), y, ccz + math.sin(a2))
        glEnd()

        # Center spot & penalty spots
        for sx, sz in ((cx, cz), (11.0, cz), (PITCH_LENGTH - 11.0, cz)):
            glBegin(GL_TRIANGLE_FAN)
            glVertex3f(sx, y + 0.005, sz)
            for i in range(13):
                a = 2.0 * math.pi * i / 12
                glVertex3f(sx + 0.25 * math.cos(a), y + 0.005, sz + 0.25 * math.sin(a))
            glEnd()

        # Corner flags
        for fx, fz in ((0, 0), (0, PITCH_WIDTH), (PITCH_LENGTH, 0), (PITCH_LENGTH, PITCH_WIDTH)):
            glColor3f(*LINE_WHITE)
            glLineWidth(2.0)
            glBegin(GL_LINES)
            glVertex3f(fx, 0.0, fz)
            glVertex3f(fx, 1.5, fz)
            glEnd()
            glColor3f(0.92, 0.20, 0.15)
            glBegin(GL_TRIANGLES)
            glVertex3f(fx, 1.5, fz)
            glVertex3f(fx, 1.15, fz)
            glVertex3f(fx + (0.45 if fx == 0 else -0.45), 1.32, fz)
            glEnd()

        glLineWidth(1.0)
        glEnable(GL_LIGHTING)

        # 3D goals with posts, crossbar, and semi-transparent net mesh
        self._draw_goals_static()

        glEndList()

    def _draw_stadium_stands(self):
        """Draw low-profile tiered stadium stands & 4 corner floodlights."""
        tiers = [
            (7.5, 11.5, 0.0, 3.0, (0.13, 0.16, 0.23)),
            (11.5, 15.5, 3.0, 6.2, (0.16, 0.20, 0.29)),
            (15.5, 19.5, 6.2, 9.5, (0.12, 0.15, 0.22)),
        ]
        # North & West/East stands (leave South camera side open so Camera 0/1/2 never clip)
        for d0, d1, y0, y1, col in tiers:
            glColor3f(*col)
            glBegin(GL_QUADS)
            # Far sideline (z < 0)
            glVertex3f(-d1, y0, -d0);               glVertex3f(PITCH_LENGTH + d1, y0, -d0)
            glVertex3f(PITCH_LENGTH + d1, y1, -d1); glVertex3f(-d1, y1, -d1)
            # Left end stand (x < 0)
            glVertex3f(-d0, y0, -d0);               glVertex3f(-d0, y0, PITCH_WIDTH + d0)
            glVertex3f(-d1, y1, PITCH_WIDTH + d1);  glVertex3f(-d1, y1, -d1)
            # Right end stand (x > PITCH_LENGTH)
            glVertex3f(PITCH_LENGTH + d0, y0, PITCH_WIDTH + d0)
            glVertex3f(PITCH_LENGTH + d0, y0, -d0)
            glVertex3f(PITCH_LENGTH + d1, y1, -d1)
            glVertex3f(PITCH_LENGTH + d1, y1, PITCH_WIDTH + d1)
            glEnd()

        # 4 corner stadium floodlight towers
        glDisable(GL_LIGHTING)
        for tx, tz in ((-10.0, -10.0), (PITCH_LENGTH + 10.0, -10.0),
                       (-10.0, PITCH_WIDTH + 10.0), (PITCH_LENGTH + 10.0, PITCH_WIDTH + 10.0)):
            glColor3f(0.28, 0.31, 0.38)
            glLineWidth(4.0)
            glBegin(GL_LINES)
            glVertex3f(tx, 0.0, tz)
            glVertex3f(tx, 24.0, tz)
            glEnd()
            glColor3f(0.95, 0.97, 1.0)
            glPointSize(9.0)
            glBegin(GL_POINTS)
            glVertex3f(tx, 24.3, tz)
            glEnd()
        glPointSize(1.0)
        glLineWidth(1.0)
        glEnable(GL_LIGHTING)

    def _draw_perimeter_boards(self):
        h = 1.1
        pad = 4.5
        segments = [
            (-pad, -pad, PITCH_LENGTH + pad, -pad),
            (-pad, PITCH_WIDTH + pad, PITCH_LENGTH + pad, PITCH_WIDTH + pad),
            (-pad, -pad, -pad, PITCH_WIDTH + pad),
            (PITCH_LENGTH + pad, -pad, PITCH_LENGTH + pad, PITCH_WIDTH + pad),
        ]
        for x1, z1, x2, z2 in segments:
            glColor3f(*AD_BOARD_BG)
            glBegin(GL_QUADS)
            glVertex3f(x1, 0.0, z1)
            glVertex3f(x2, 0.0, z2)
            glVertex3f(x2, h, z2)
            glVertex3f(x1, h, z1)
            glEnd()
            glColor3f(*AD_BOARD_TRIM)
            glLineWidth(2.0)
            glBegin(GL_LINES)
            glVertex3f(x1, h + 0.01, z1)
            glVertex3f(x2, h + 0.01, z2)
            glEnd()

    def _draw_goals_static(self):
        half_w = GOAL_WIDTH / 2.0
        z1 = PITCH_WIDTH / 2.0 - half_w
        z2 = PITCH_WIDTH / 2.0 + half_w
        post_r = 0.075

        for gx, outward in ((0.0, -1.0), (PITCH_LENGTH, 1.0)):
            back_x = gx + outward * GOAL_DEPTH
            glColor3f(0.96, 0.96, 0.98)

            # Vertical goalposts
            for pz in (z1, z2):
                glPushMatrix()
                glTranslatef(gx, 0.0, pz)
                glRotatef(-90.0, 1.0, 0.0, 0.0)
                gluCylinder(self._quadric, post_r, post_r, GOAL_HEIGHT, 10, 1)
                glPopMatrix()

            # Crossbar
            glPushMatrix()
            glTranslatef(gx, GOAL_HEIGHT, z1)
            gluCylinder(self._quadric, post_r, post_r, GOAL_WIDTH, 10, 1)
            glPopMatrix()

            # Back support frame & net mesh
            glDisable(GL_LIGHTING)
            glColor3f(0.85, 0.87, 0.90)
            glLineWidth(2.2)
            glBegin(GL_LINES)
            for pz in (z1, z2):
                glVertex3f(gx, GOAL_HEIGHT, pz)
                glVertex3f(back_x, GOAL_HEIGHT, pz)
                glVertex3f(back_x, GOAL_HEIGHT, pz)
                glVertex3f(back_x, 0.0, pz)
                glVertex3f(gx, 0.0, pz)
                glVertex3f(back_x, 0.0, pz)
            glVertex3f(back_x, GOAL_HEIGHT, z1)
            glVertex3f(back_x, GOAL_HEIGHT, z2)
            glVertex3f(back_x, 0.0, z1)
            glVertex3f(back_x, 0.0, z2)
            glEnd()

            # Net mesh grid
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glColor4f(0.90, 0.93, 0.97, 0.35)
            glLineWidth(1.0)
            glBegin(GL_LINES)
            for k in range(1, 14):
                zz = z1 + (z2 - z1) * k / 14.0
                glVertex3f(back_x, 0.0, zz)
                glVertex3f(back_x, GOAL_HEIGHT, zz)
                glVertex3f(gx, GOAL_HEIGHT, zz)
                glVertex3f(back_x, GOAL_HEIGHT, zz)
            for k in range(1, 6):
                yy = GOAL_HEIGHT * k / 6.0
                glVertex3f(back_x, yy, z1)
                glVertex3f(back_x, yy, z2)
                glVertex3f(gx, yy, z1)
                glVertex3f(back_x, yy, z1)
                glVertex3f(gx, yy, z2)
                glVertex3f(back_x, yy, z2)
            for k in range(1, 5):
                xx = gx + (back_x - gx) * k / 5.0
                glVertex3f(xx, 0.0, z1);         glVertex3f(xx, GOAL_HEIGHT, z1)
                glVertex3f(xx, 0.0, z2);         glVertex3f(xx, GOAL_HEIGHT, z2)
                glVertex3f(xx, GOAL_HEIGHT, z1); glVertex3f(xx, GOAL_HEIGHT, z2)
            glEnd()
            glDisable(GL_BLEND)
            glEnable(GL_LIGHTING)

    # ------------------------------------------------------------------ #
    # articulated 3D players & ball
    # ------------------------------------------------------------------ #
    def _draw_limb(self, radius, length):
        """Draw cylinder + end spheres downward along -Y from origin."""
        glPushMatrix()
        glRotatef(90.0, 1.0, 0.0, 0.0)
        gluSphere(self._quadric, radius, 8, 6)
        gluCylinder(self._quadric, radius, radius * 0.88, length, 8, 1)
        glTranslatef(0.0, 0.0, length)
        gluSphere(self._quadric, radius * 0.88, 8, 6)
        glPopMatrix()

    def _draw_player(self, pstate, team_name):
        if pstate.get("sent_off", False):
            return
        x, z = pstate["position"]
        facing = pstate.get("facing", 0.0)
        speed = pstate.get("speed", 0.0)
        stride = pstate.get("stride", 0.0)
        kick = pstate.get("kick", 0.0)
        is_gk = pstate.get("is_gk", False)
        has_ball = pstate.get("has_ball", False)

        if team_name == "home":
            jersey = GK_HOME_JERSEY if is_gk else HOME_JERSEY
            stripe = HOME_STRIPE
            shorts = GK_SHORTS if is_gk else HOME_SHORTS
            socks = GK_HOME_JERSEY if is_gk else HOME_JERSEY
        else:
            jersey = GK_AWAY_JERSEY if is_gk else AWAY_JERSEY
            stripe = AWAY_STRIPE
            shorts = GK_SHORTS if is_gk else AWAY_SHORTS
            socks = GK_AWAY_JERSEY if is_gk else AWAY_JERSEY

        # Ball-carrier ring on turf
        if has_ball:
            glDisable(GL_LIGHTING)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glColor4f(1.0, 0.88, 0.22, 0.85)
            glLineWidth(2.6)
            glBegin(GL_LINE_LOOP)
            for k in range(24):
                a = 2.0 * math.pi * k / 24
                glVertex3f(x + 0.65 * math.cos(a), 0.04, z + 0.65 * math.sin(a))
            glEnd()
            glDisable(GL_BLEND)
            glEnable(GL_LIGHTING)

        # Contact shadow
        self._draw_shadow((x, z), 0.0, 0.45)

        run_amp = min(1.0, speed / 5.5)
        leg_angle = math.sin(stride) * run_amp * 34.0
        arm_angle = -leg_angle * 0.75
        kick_extra = (math.sin(max(0.0, (0.30 - kick) / 0.30) * math.pi) * 58.0
                      if kick > 0.0 else 0.0)

        glPushMatrix()
        glTranslatef(x, 0.0, z)
        # Local +X = forward, +Y = up, +Z = player right
        glRotatef(-math.degrees(facing), 0.0, 1.0, 0.0)

        # Goalkeeper dive tilt or running vertical bounce
        dive = pstate.get("dive", 0.0) if is_gk else 0.0
        if abs(dive) > 0.05:
            glTranslatef(0.0, abs(dive) * 0.55, 0.0)
            glRotatef(dive * 68.0, 1.0, 0.0, 0.0)
        else:
            bob = abs(math.sin(stride)) * run_amp * 0.045
            glTranslatef(0.0, bob, 0.0)

        # Pelvis / shorts base
        glPushMatrix()
        glTranslatef(0.0, 0.86, 0.0)
        glScalef(0.76, 0.65, 1.05)
        glColor3f(*shorts)
        gluSphere(self._quadric, 0.22, 10, 8)
        glPopMatrix()

        # Left & right legs
        for side, angle in ((-1.0, -leg_angle), (1.0, leg_angle + kick_extra)):
            glPushMatrix()
            glTranslatef(0.0, 0.86, side * 0.13)
            glRotatef(angle, 0.0, 0.0, 1.0)
            # Shorts thigh
            glColor3f(*shorts)
            self._draw_limb(0.095, 0.34)
            # Sock / lower leg
            glTranslatef(0.0, -0.34, 0.0)
            glColor3f(*socks)
            self._draw_limb(0.072, 0.38)
            # Cleat boot
            glTranslatef(0.05, -0.40, 0.0)
            glScalef(1.45, 0.65, 0.85)
            glColor3f(*BOOT_DARK)
            gluSphere(self._quadric, 0.085, 8, 6)
            glPopMatrix()

        # Torso / jersey
        glPushMatrix()
        glTranslatef(0.0, 0.92, 0.0)
        glRotatef(-90.0, 1.0, 0.0, 0.0)
        glScalef(0.74, 1.12, 1.0)
        glColor3f(*jersey)
        gluCylinder(self._quadric, 0.21, 0.24, 0.48, 12, 1)
        # Chest accent band
        if not is_gk:
            glTranslatef(0.0, 0.0, 0.20)
            glColor3f(*stripe)
            gluCylinder(self._quadric, 0.228, 0.236, 0.14, 12, 1)
        glPopMatrix()

        # Shoulders cap
        glPushMatrix()
        glTranslatef(0.0, 1.40, 0.0)
        glScalef(0.72, 0.45, 1.14)
        glColor3f(*jersey)
        gluSphere(self._quadric, 0.235, 10, 8)
        glPopMatrix()

        # Left & right arms
        for side, angle in ((-1.0, -arm_angle), (1.0, arm_angle)):
            glPushMatrix()
            glTranslatef(0.0, 1.38, side * 0.26)
            glRotatef(angle, 0.0, 0.0, 1.0)
            # Short sleeve
            glColor3f(*jersey)
            self._draw_limb(0.068, 0.20)
            # Forearm
            glTranslatef(0.0, -0.20, 0.0)
            glColor3f(*SKIN_TONE)
            self._draw_limb(0.055, 0.25)
            glPopMatrix()

        # Neck & head
        glPushMatrix()
        glTranslatef(0.0, 1.47, 0.0)
        glRotatef(-90.0, 1.0, 0.0, 0.0)
        glColor3f(*SKIN_TONE)
        gluCylinder(self._quadric, 0.065, 0.065, 0.09, 8, 1)
        glPopMatrix()

        glPushMatrix()
        glTranslatef(0.0, 1.63, 0.0)
        glColor3f(*SKIN_TONE)
        gluSphere(self._quadric, 0.145, 12, 10)
        # Hair cap
        glTranslatef(-0.02, 0.04, 0.0)
        glColor3f(*HAIR_DARK)
        gluSphere(self._quadric, 0.132, 10, 8)
        glPopMatrix()

        glPopMatrix()

    def _draw_ball(self, position_xz, height, orientation=None):
        x, z = position_xz
        r = VISUAL_BALL_RADIUS
        draw_y = max(r, height)

        # Subtle turf ring directly beneath the ball so it always stands out
        glDisable(GL_LIGHTING)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(1.0, 0.85, 0.15, 0.70)
        glLineWidth(2.2)
        glBegin(GL_LINE_LOOP)
        ring_r = r * 1.9
        for k in range(20):
            a = 2.0 * math.pi * k / 20
            glVertex3f(x + ring_r * math.cos(a), 0.03, z + ring_r * math.sin(a))
        glEnd()
        glDisable(GL_BLEND)
        glEnable(GL_LIGHTING)

        glPushMatrix()
        glTranslatef(x, draw_y, z)

        if orientation is not None:
            qx, qy, qz, qw = orientation
            qw = max(-1.0, min(1.0, qw))
            ang_rad = 2.0 * math.acos(qw)
            s = math.sqrt(max(0.0, 1.0 - qw * qw))
            if s > 1e-4:
                glRotatef(math.degrees(ang_rad), qx / s, qy / s, qz / s)

        glColor3f(*BALL_WHITE)
        gluSphere(self._quadric, r, 16, 12)

        # High-contrast match-ball bands + accent panels so spin and ball are unmistakable
        glDisable(GL_LIGHTING)
        glColor3f(*BALL_PANEL)
        glLineWidth(2.6)
        for rx, ry in ((0, 0), (90, 0), (0, 90)):
            glPushMatrix()
            if rx:
                glRotatef(rx, 1, 0, 0)
            if ry:
                glRotatef(ry, 0, 1, 0)
            glBegin(GL_LINE_LOOP)
            for k in range(20):
                a = 2.0 * math.pi * k / 20
                glVertex3f((r + 0.006) * math.cos(a),
                           (r + 0.006) * math.sin(a), 0.0)
            glEnd()
            glPopMatrix()
        # High-vis orange match-ball accents on opposite poles
        glColor3f(0.95, 0.42, 0.08)
        for sx in (-1.0, 1.0):
            glPushMatrix()
            glTranslatef(sx * r * 0.72, 0.0, 0.0)
            gluSphere(self._quadric, r * 0.34, 8, 6)
            glPopMatrix()
        glLineWidth(1.0)
        glEnable(GL_LIGHTING)
        glPopMatrix()

    def _draw_shadow(self, position_xz, height, radius):
        x, z = position_xz
        alpha = max(0.0, 1.0 - height / 8.0)
        if alpha <= 0:
            return
        glDisable(GL_LIGHTING)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColor4f(0.0, 0.0, 0.0, 0.34 * alpha)
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(x, 0.015, z)
        slices = 14
        for i in range(slices + 1):
            a = 2.0 * math.pi * i / slices
            glVertex3f(x + radius * math.cos(a), 0.015,
                       z + radius * math.sin(a))
        glEnd()
        glDisable(GL_BLEND)
        glEnable(GL_LIGHTING)

    # ------------------------------------------------------------------ #
    # frame rendering & HUD
    # ------------------------------------------------------------------ #
    def draw(self, physics_engine, minute, score,
             elapsed_seconds=0.0, banner="", banner_active=False,
             stats=None, formations=("4-4-2", "4-4-2")):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        curr = self._curr_states
        if curr is None:
            curr = physics_engine.get_all_states()
            self._curr_states = curr

        self._apply_camera()
        if self._pitch_list is not None:
            glCallList(self._pitch_list)

        alpha = self._alpha
        prev = self._prev_states

        def interp(a, b, f):
            if a is None:
                return b
            return (a[0] + (b[0] - a[0]) * f,
                    a[1] + (b[1] - a[1]) * f)

        for team_name in ("home", "away"):
            team_players = curr.get("players", {}).get(team_name, [])
            prev_players = (prev.get("players", {}).get(team_name, [])
                            if prev else [])
            for i, cur in enumerate(team_players):
                prev_p = prev_players[i] if i < len(prev_players) else cur
                pstate = dict(cur)
                pstate["position"] = interp(prev_p["position"], cur["position"], alpha)
                self._draw_player(pstate, team_name)

        cur_ball = curr["ball"]
        prev_ball = prev["ball"] if prev else cur_ball
        bpos = interp(prev_ball["position"], cur_ball["position"], alpha)
        bh = prev_ball["height"] + (cur_ball["height"] - prev_ball["height"]) * alpha
        self._draw_shadow(bpos, bh, VISUAL_BALL_RADIUS * (1.35 + min(bh, 3.0) * 0.15))
        self._draw_ball(bpos, bh, cur_ball.get("orientation"))

        self._hud_score = score
        self._hud_minute = minute
        self._hud_seconds = elapsed_seconds
        self._hud_carrier = curr.get("carrier_name", "")
        self._hud_banner = banner
        self._hud_banner_active = banner_active
        self._hud_stats = stats
        self._hud_formations = formations

        self._update_minimap(curr)

    def _upload_surface_tex(self, surf, tex_id):
        tobytes = getattr(pygame.image, "tobytes", pygame.image.tostring)
        raw = tobytes(surf, "RGBA", False)
        if tex_id is None:
            tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, surf.get_width(), surf.get_height(),
                     0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
        return tex_id, surf.get_size()

    def _draw_tex_quad(self, tex_id, x, y, w, h):
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex2f(x, y)
        glTexCoord2f(1, 0); glVertex2f(x + w, y)
        glTexCoord2f(1, 1); glVertex2f(x + w, y + h)
        glTexCoord2f(0, 1); glVertex2f(x, y + h)
        glEnd()

    def _update_minimap(self, curr):
        mw, mh = self._map_size
        surf = pygame.Surface((mw, mh), pygame.SRCALPHA)
        pygame.draw.rect(surf, (10, 18, 14, 195), (0, 0, mw, mh), border_radius=6)
        pygame.draw.rect(surf, (180, 210, 190, 180), (4, 4, mw - 8, mh - 8), width=1)
        pygame.draw.line(surf, (180, 210, 190, 140), (mw // 2, 4), (mw // 2, mh - 4), 1)
        pygame.draw.circle(surf, (180, 210, 190, 140), (mw // 2, mh // 2), 14, 1)

        def to_px(pos):
            px = int(4 + max(0.0, min(1.0, pos[0] / PITCH_LENGTH)) * (mw - 8))
            py = int(4 + max(0.0, min(1.0, pos[1] / PITCH_WIDTH)) * (mh - 8))
            return px, py

        for t_name in ("home", "away"):
            for pstate in curr.get("players", {}).get(t_name, []):
                is_gk = pstate.get("is_gk", False)
                if t_name == "home":
                    col = (255, 145, 30) if is_gk else (60, 140, 255)
                else:
                    col = (30, 210, 130) if is_gk else (245, 245, 250)
                pygame.draw.circle(surf, col, to_px(pstate["position"]), 3)

        bpos = curr["ball"]["position"]
        pygame.draw.circle(surf, (255, 225, 45), to_px(bpos), 4)
        pygame.draw.circle(surf, (20, 20, 20), to_px(bpos), 4, 1)
        self._map_tex, _ = self._upload_surface_tex(surf, self._map_tex)

    def draw_hud_overlay(self):
        """Draw scoreboard, event callouts, minimap, and controls in 2D OpenGL."""
        if self.font is None:
            return

        total_sec = int(self._hud_seconds)
        mm, ss = total_sec // 60, total_sec % 60
        cam_label = CAMERA_MODES[self.camera_mode][1]
        score_key = (
            self.paused, self.finished, self.replay_active, self.scrub_active,
            self._hud_score, mm, ss, cam_label, self._hud_carrier,
        )
        if score_key != self._hud_key or self._hud_tex is None:
            clock_str = "FULL TIME" if self.finished else f"{mm:02d}:{ss:02d}"
            parts = [
                f"BAR  {self._hud_score[0]} - {self._hud_score[1]}  MAD",
                clock_str,
                cam_label,
            ]
            if self._hud_carrier:
                parts.insert(2, self._hud_carrier)
            text = "   |   ".join(parts)
            if self.replay_active:
                text = "GOAL REPLAY   |   " + text
            elif self.scrub_active:
                text = "TIMELINE SCRUB   |   " + text
            elif self.paused:
                text = "PAUSED   |   " + text
            img = self.font.render(text, True, (245, 248, 255))
            pad_x, pad_y = 14, 9
            w = img.get_width() + pad_x * 2
            h = img.get_height() + pad_y * 2
            panel = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(panel, (12, 16, 26, 200), (0, 0, w, h), border_radius=6)
            border_col = (240, 175, 50, 220) if self.replay_active else (70, 130, 235, 190)
            pygame.draw.rect(panel, border_col, (0, 0, w, h), width=1, border_radius=6)
            panel.blit(img, (pad_x, pad_y))
            self._hud_tex, self._hud_size = self._upload_surface_tex(panel, self._hud_tex)
            self._hud_key = score_key

        banner_show = self._hud_banner_active and bool(self._hud_banner)
        if banner_show:
            if self._hud_banner != self._banner_key or self._banner_tex is None:
                bimg = self.banner_font.render(self._hud_banner, True, (255, 245, 210))
                bw, bh = bimg.get_width() + 28, bimg.get_height() + 14
                bpanel = pygame.Surface((bw, bh), pygame.SRCALPHA)
                pygame.draw.rect(bpanel, (16, 22, 34, 215), (0, 0, bw, bh), border_radius=8)
                pygame.draw.rect(bpanel, (240, 190, 60, 220), (0, 0, bw, bh), width=2, border_radius=8)
                bpanel.blit(bimg, (14, 7))
                self._banner_tex, self._banner_size = self._upload_surface_tex(
                    bpanel, self._banner_tex)
                self._banner_key = self._hud_banner

        if self._hint_key != self.muted or self._hint_tex is None:
            mute_tag = "M: Unmute" if self.muted else "M: Mute"
            hint_txt = (
                f"1-4: Cam   F: Formation   S: Stats   [/]: Scrub   SPACE: Pause   R: Reset   {mute_tag}"
            )
            himg = self.hint_font.render(hint_txt, True, (215, 222, 235))
            hw, hh = himg.get_width() + 20, himg.get_height() + 10
            hpanel = pygame.Surface((hw, hh), pygame.SRCALPHA)
            pygame.draw.rect(hpanel, (12, 16, 26, 175), (0, 0, hw, hh), border_radius=5)
            hpanel.blit(himg, (10, 5))
            self._hint_tex, self._hint_size = self._upload_surface_tex(hpanel, self._hint_tex)
            self._hint_key = self.muted

        if self.show_stats and self._hud_stats is not None:
            hs, aws = self._hud_stats["home"], self._hud_stats["away"]
            tot_p = max(0.01, hs["possession_seconds"] + aws["possession_seconds"])
            hp = hs["possession_seconds"] / tot_p * 100.0
            ap = aws["possession_seconds"] / tot_p * 100.0
            s_key = (
                round(hs["xg"], 2), round(aws["xg"], 2),
                hs["shots"], aws["shots"],
                hs["shots_on_target"], aws["shots_on_target"],
                hs["passes_completed"], aws["passes_completed"],
                hs["tackles_won"], aws["tackles_won"],
                hs["fouls"], aws["fouls"],
                hs["yellow_cards"], aws["yellow_cards"],
                hs["offsides"], aws["offsides"],
                int(hp), self._hud_formations,
            )
            if s_key != self._stats_key or self._stats_tex is None:
                rows = [
                    f"BAR ({self._hud_formations[0]})  vs  MAD ({self._hud_formations[1]})",
                    f"Possession:  {hp:4.0f}%  |  {ap:4.0f}%",
                    f"xG:          {hs['xg']:4.2f}  |  {aws['xg']:4.2f}",
                    f"Shots (OT):  {hs['shots']} ({hs['shots_on_target']})  |  {aws['shots']} ({aws['shots_on_target']})",
                    f"Passes:      {hs['passes_completed']}/{hs['passes_attempted']}  |  {aws['passes_completed']}/{aws['passes_attempted']}",
                    f"Tackles:     {hs['tackles_won']}  |  {aws['tackles_won']}",
                    f"Fouls / YC:  {hs['fouls']} ({hs['yellow_cards']}Y)  |  {aws['fouls']} ({aws['yellow_cards']}Y)",
                    f"Offsides:    {hs['offsides']}  |  {aws['offsides']}",
                ]
                rendered = [self.hint_font.render(row, True, (235, 242, 252)) for row in rows]
                sw = max(im.get_width() for im in rendered) + 24
                sh = len(rendered) * 20 + 16
                sp = pygame.Surface((sw, sh), pygame.SRCALPHA)
                pygame.draw.rect(sp, (12, 16, 26, 215), (0, 0, sw, sh), border_radius=8)
                pygame.draw.rect(sp, (70, 130, 235, 190), (0, 0, sw, sh), width=1, border_radius=8)
                for idx, im in enumerate(rendered):
                    sp.blit(im, (12, 8 + idx * 20))
                self._stats_tex, self._stats_size = self._upload_surface_tex(sp, self._stats_tex)
                self._stats_key = s_key

        glPushAttrib(GL_ENABLE_BIT | GL_COLOR_BUFFER_BIT | GL_TEXTURE_BIT | GL_CURRENT_BIT)
        glDisable(GL_LIGHTING)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_FOG)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_TEXTURE_2D)
        glColor4f(1.0, 1.0, 1.0, 1.0)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, self.width, self.height, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        sw, sh = self._hud_size
        self._draw_tex_quad(self._hud_tex, 16, 16, sw, sh)

        if banner_show and self._banner_tex is not None:
            bw, bh = self._banner_size
            self._draw_tex_quad(self._banner_tex, (self.width - bw) / 2.0, 68, bw, bh)

        hw, hh = self._hint_size
        self._draw_tex_quad(self._hint_tex, 16, self.height - hh - 14, hw, hh)

        if self._map_tex is not None:
            mw, mh = self._map_size
            self._draw_tex_quad(self._map_tex, self.width - mw - 16,
                                self.height - mh - 14, mw, mh)

        if self.show_stats and self._stats_tex is not None:
            stw, sth = self._stats_size
            self._draw_tex_quad(self._stats_tex, self.width - stw - 16, 16, stw, sth)

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopAttrib()

    def set_states(self, prev_states, curr_states, alpha):
        self._prev_states = prev_states
        self._curr_states = curr_states
        self._alpha = alpha
