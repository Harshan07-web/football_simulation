"""Pure rendering layer. Everything here only *reads* from a Match
object (pitch, player positions, ball position, score) and draws it.
Nothing in this file ever mutates simulation state."""

import pygame

# --- layout ---------------------------------------------------------
MARGIN = 40          # px border of green around the pitch itself
SCALE = 10           # 1 meter = 10 px
HUD_HEIGHT = 60      # top strip for score / clock

# --- colors -----------------------------------------------------------
GREEN = (36, 120, 60)
LINE_WHITE = (235, 235, 235)
HOME_COLOR = (0, 90, 200)      # Barcelona-ish blue
AWAY_COLOR = (230, 230, 230)   # Madrid-ish white
AWAY_OUTLINE = (60, 60, 60)
BALL_COLOR = (255, 220, 40)
TEXT_COLOR = (255, 255, 255)
GK_HOME_COLOR = (255, 150, 0)
GK_AWAY_COLOR = (0, 200, 120)


def world_to_screen(pos):
    """Convert a (x, y) position in meters (simulation space) to a
    pixel position on screen."""
    x = int(pos[0] * SCALE) + MARGIN
    y = int(pos[1] * SCALE) + MARGIN + HUD_HEIGHT
    return x, y


class Renderer:
    def __init__(self, match, screen):
        self.match = match
        self.screen = screen
        self.font = pygame.font.SysFont("arial", 22, bold=True)
        self.small_font = pygame.font.SysFont("arial", 16)

    # ------------------------------------------------------------------
    def draw(self):
        self.screen.fill((15, 15, 15))
        self._draw_pitch()
        self._draw_players()
        self._draw_ball()
        self._draw_hud()

    # ------------------------------------------------------------------
    def _draw_pitch(self):
        pitch = self.match.pitch
        top_left = world_to_screen((0, 0))
        w = int(pitch.length * SCALE)
        h = int(pitch.width * SCALE)
        rect = pygame.Rect(top_left[0], top_left[1], w, h)

        pygame.draw.rect(self.screen, GREEN, rect)
        pygame.draw.rect(self.screen, LINE_WHITE, rect, width=2)

        # halfway line
        mid_x = world_to_screen((pitch.length / 2, 0))[0]
        pygame.draw.line(
            self.screen, LINE_WHITE,
            (mid_x, top_left[1]), (mid_x, top_left[1] + h), 2,
        )

        # center circle
        center = world_to_screen(pitch.center)
        pygame.draw.circle(
            self.screen, LINE_WHITE, center,
            int(pitch.center_circle_radius * SCALE), 2,
        )

        # penalty boxes (both ends)
        box_l = int(pitch.penalty_box_length * SCALE)
        box_w = int(pitch.penalty_box_width * SCALE)
        box_y = world_to_screen((0, 34 - pitch.penalty_box_width / 2))[1]

        home_box = pygame.Rect(top_left[0], box_y, box_l, box_w)
        away_box = pygame.Rect(top_left[0] + w - box_l, box_y, box_l, box_w)
        pygame.draw.rect(self.screen, LINE_WHITE, home_box, width=2)
        pygame.draw.rect(self.screen, LINE_WHITE, away_box, width=2)

    def _draw_players(self):
        self._draw_team(self.match.home, HOME_COLOR, GK_HOME_COLOR)
        self._draw_team(self.match.away, AWAY_COLOR, GK_AWAY_COLOR, outline=AWAY_OUTLINE)

    def _draw_team(self, team, color, gk_color, outline=None):
        for player in team.players:
            pos = world_to_screen(player.position)
            pygame.draw.circle(self.screen, color, pos, 9)
            if outline:
                pygame.draw.circle(self.screen, outline, pos, 9, 1)
            self._label(player.name.split()[0], pos)

        gk_pos = world_to_screen(team.goalkeeper.position)
        pygame.draw.circle(self.screen, gk_color, gk_pos, 9)
        self._label(team.goalkeeper.name.split()[0], gk_pos)

    def _label(self, text, pos):
        img = self.small_font.render(text, True, TEXT_COLOR)
        self.screen.blit(img, (pos[0] - img.get_width() // 2, pos[1] + 10))

    def _draw_ball(self):
        pos = world_to_screen(self.match.ball_position)
        pygame.draw.circle(self.screen, BALL_COLOR, pos, 5)
        pygame.draw.circle(self.screen, (0, 0, 0), pos, 5, 1)

    def _draw_hud(self):
        m = self.match
        score_text = f"{m.home.name} {m.home_goals} - {m.away_goals} {m.away.name}"
        clock_text = f"{m.minute}'" if not m.finished else "FULL TIME"

        score_img = self.font.render(score_text, True, TEXT_COLOR)
        clock_img = self.font.render(clock_text, True, TEXT_COLOR)

        self.screen.blit(score_img, (MARGIN, 15))
        self.screen.blit(
            clock_img,
            (self.screen.get_width() - MARGIN - clock_img.get_width(), 15),
        )