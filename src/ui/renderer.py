import math

import pygame

# --- layout ---------------------------------------------------------
MARGIN = 40          # px border of green around the pitch itself
SCALE = 10           # 1 meter = 10 px
HUD_HEIGHT = 60      # top strip for score / clock

# --- colours ----------------------------------------------------------
GREEN = (36, 120, 60)
LINE_WHITE = (235, 235, 235)
HOME_COLOR = (0, 90, 200)      # Barcelona-ish blue
AWAY_COLOR = (230, 230, 230)   # Madrid-ish white
AWAY_OUTLINE = (60, 60, 60)
BALL_COLOR = (255, 220, 40)
TEXT_COLOR = (255, 255, 255)
GK_HOME_COLOR = (255, 150, 0)
GK_AWAY_COLOR = (0, 200, 120)
CARRIER_RING = (255, 255, 0)   # highlight around the player on the ball

OVERLAY_BG = (0, 0, 0, 200)    # semi-transparent panel background
HINT_COLOR = (180, 180, 180)

COMMENTARY_LINES = 5           # how many recent commentary lines to show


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
        self.tiny_font = pygame.font.SysFont("arial", 14)

        self.show_stats = False
        self.goal_flash = 0          # frames remaining for the GOAL! flash
        self.goal_text = ""
        self.overlay = None          # (title, lines) when a pause overlay is shown

    # ------------------------------------------------------------------
    def draw(self):
        self.screen.fill((15, 15, 15))
        self._draw_pitch()
        self._draw_players()
        self._draw_ball()
        self._draw_commentary()
        self._draw_hud()

        if self.goal_flash > 0:
            self._draw_goal_flash()

        if self.overlay:
            self._draw_overlay(*self.overlay)

        if self.show_stats:
            self._draw_stats_panel()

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
            if player is self.match.ball_carrier:
                pygame.draw.circle(self.screen, CARRIER_RING, pos, 13, 2)
            self._label(player.name.split()[0], pos)

        gk_pos = world_to_screen(team.goalkeeper.position)
        pygame.draw.circle(self.screen, gk_color, gk_pos, 9)
        if team.goalkeeper is self.match.ball_carrier:
            pygame.draw.circle(self.screen, CARRIER_RING, gk_pos, 13, 2)
        self._label(team.goalkeeper.name.split()[0], gk_pos)

    def _label(self, text, pos):
        img = self.small_font.render(text, True, TEXT_COLOR)
        self.screen.blit(img, (pos[0] - img.get_width() // 2, pos[1] + 10))

    def _draw_ball(self):
        pos = world_to_screen(self.match.ball_position)
        pygame.draw.circle(self.screen, BALL_COLOR, pos, 5)
        pygame.draw.circle(self.screen, (0, 0, 0), pos, 5, 1)

    # ------------------------------------------------------------------
    def _draw_commentary(self):
        """Recent commentary as a semi-transparent ticker along the
        bottom edge of the pitch."""
        lines = list(self.match.commentary_log)
        if not lines:
            return

        pitch = self.match.pitch
        top_left = world_to_screen((0, 0))
        w = int(pitch.length * SCALE)

        visible = lines[-COMMENTARY_LINES:]
        band_h = 16 * len(visible) + 14
        band = pygame.Surface((w, band_h), pygame.SRCALPHA)
        band.fill((0, 0, 0, 210))
        pygame.draw.rect(band, LINE_WHITE, band.get_rect(), width=1, border_radius=4)

        for i, line in enumerate(visible):
            img = self.tiny_font.render(line, True, TEXT_COLOR)
            band.blit(img, (10, 7 + i * 16))

        self.screen.blit(band, (top_left[0], top_left[1] + int(pitch.width * SCALE) - band_h))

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

        total_possession = m.home.possession_minutes + m.away.possession_minutes
        if total_possession:
            home_pct = m.home.possession_minutes / total_possession * 100
            away_pct = m.away.possession_minutes / total_possession * 100
            poss_text = (f"{m.home.name} {home_pct:.0f}%  |  "
                         f"{away_pct:.0f}% {m.away.name}")
            poss_img = self.small_font.render(poss_text, True, TEXT_COLOR)
            self.screen.blit(
                poss_img,
                ((self.screen.get_width() - poss_img.get_width()) // 2, 42),
            )

        hint = ("SPACE pause   +/- speed   S stats   ESC quit")
        hint_img = self.tiny_font.render(hint, True, HINT_COLOR)
        self.screen.blit(hint_img, (MARGIN, self.screen.get_height() - 22))

    # ------------------------------------------------------------------
    def _draw_goal_flash(self):
        self.goal_flash -= 1
        alpha = int(100 + 155 * abs(math.sin(self.goal_flash * 0.25)))
        img = self.font.render(self.goal_text, True, TEXT_COLOR)
        img.set_alpha(alpha)
        rect = img.get_rect(center=(self.screen.get_width() // 2,
                                    self.screen.get_height() // 2))
        self.screen.blit(img, rect)

    def _draw_overlay(self, title, lines):
        w, h = 520, 120 + 22 * len(lines)
        rect = pygame.Rect(0, 0, w, h)
        rect.center = (self.screen.get_width() // 2, self.screen.get_height() // 2)

        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        panel.fill(OVERLAY_BG)
        pygame.draw.rect(panel, LINE_WHITE, panel.get_rect(), width=2, border_radius=8)

        title_img = self.font.render(title, True, TEXT_COLOR)
        panel.blit(title_img, ((w - title_img.get_width()) // 2, 18))

        for i, line in enumerate(lines):
            img = self.small_font.render(line, True, TEXT_COLOR)
            panel.blit(img, ((w - img.get_width()) // 2, 56 + i * 22))

        self.screen.blit(panel, rect)

    def _draw_stats_panel(self):
        m = self.match
        lines = [
            "MATCH STATISTICS",
            "",
            f"Shots:        {m.home.name} {m.home.shots} ({m.home.shots_on_target} on target)",
            f"              {m.away.name} {m.away.shots} ({m.away.shots_on_target} on target)",
            f"Passes:       {m.home.name} {m.home.completed_passes}   {m.away.name} {m.away.completed_passes}",
            f"Failed:       {m.home.name} {m.home.failed_passes}   {m.away.name} {m.away.failed_passes}",
            "",
        ]
        total_possession = m.home.possession_minutes + m.away.possession_minutes
        if total_possession:
            home_pct = m.home.possession_minutes / total_possession * 100
            away_pct = m.away.possession_minutes / total_possession * 100
            lines.append(f"Possession:   {home_pct:.1f}%   {away_pct:.1f}%")
            lines.append("")

        lines.append("Goalscorers:")
        for p in m.home.players + m.away.players:
            if p.goals:
                lines.append(f"  {p.name}: {p.goals}")
        if not any(p.goals for p in m.home.players + m.away.players):
            lines.append("  none yet")

        lines.append("")
        lines.append("Distance (m):")
        for p in m.home.players + [m.home.goalkeeper] + m.away.players + [m.away.goalkeeper]:
            lines.append(f"  {p.name}: {p.distance_covered:.0f}")

        line_h = 20
        w = 430
        h = line_h * len(lines) + 24
        rect = pygame.Rect(0, 0, w, h)
        rect.center = (self.screen.get_width() // 2, self.screen.get_height() // 2)

        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        panel.fill(OVERLAY_BG)
        pygame.draw.rect(panel, LINE_WHITE, panel.get_rect(), width=2, border_radius=8)

        for i, line in enumerate(lines):
            img = self.tiny_font.render(line, True, TEXT_COLOR)
            panel.blit(img, (12, 12 + i * line_h))

        self.screen.blit(panel, rect)

    # ------------------------------------------------------------------
    # public triggers used by main.py
    # ------------------------------------------------------------------

    def show_goal(self, text):
        self.goal_text = text
        self.goal_flash = 90  # 3 seconds at 30 fps

    def show_halftime(self, home_goals, away_goals, home_name, away_name):
        self.overlay = (
            "HALF TIME",
            [f"{home_name} {home_goals} - {away_goals} {away_name}",
             "Second half kicks off shortly..."],
        )

    def show_fulltime(self, home_goals, away_goals, home_name, away_name):
        self.overlay = (
            "FULL TIME",
            [f"Final score: {home_name} {home_goals} - {away_goals} {away_name}",
             "Press ESC to exit"],
        )
