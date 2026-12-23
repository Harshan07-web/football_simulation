import os
import sys

# Ensure the src package root is on the path so this file works both
# when run directly and when imported as part of the package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame

from core.match_sim import create_match
from ui.renderer import Renderer, MARGIN, SCALE, HUD_HEIGHT

FPS = 30

# ticks (Match.tick() calls) per real second — controls how fast the
# match plays out. TICKS_PER_MINUTE ticks = 1 sim minute.
TICKS_PER_SECOND = 2

STATE_PLAYING = "playing"
STATE_GOAL = "goal"
STATE_HALFTIME = "halftime"
STATE_FULLTIME = "fulltime"

GOAL_DISPLAY_FRAMES = 90     # 3 seconds at 30 fps
HALFTIME_FRAMES = 90         # 3 seconds at 30 fps


def make_window(match):
    width = match.pitch.length * SCALE + MARGIN * 2
    height = match.pitch.width * SCALE + MARGIN * 2 + HUD_HEIGHT
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(f"{match.home.name} vs {match.away.name}")
    return screen


# -----------------------------------------------------------------------
# headless / batch modes
# -----------------------------------------------------------------------

def run_headless():
    """Run a single match as fast as possible and print the result."""
    match = create_match(quiet=True)
    while not match.finished:
        match.update()

    print(f"\nFull time: {match.home.name} {match.home_goals}-"
          f"{match.away_goals} {match.away.name}")
    match.print_stats()


def run_trials(trials):
    """Run N headless matches and print aggregate accuracy statistics."""
    if trials <= 0:
        print("Number of trials must be >= 1.")
        return

    home_name = away_name = None
    home_wins = draws = away_wins = 0
    total_goals = 0
    scorelines = {}
    possession_total = 0.0

    for _ in range(trials):
        match = create_match(quiet=True)
        while not match.finished:
            match.update()

        if home_name is None:
            home_name, away_name = match.home.name, match.away.name

        total_goals += match.home_goals + match.away_goals
        if match.home_goals > match.away_goals:
            home_wins += 1
        elif match.home_goals < match.away_goals:
            away_wins += 1
        else:
            draws += 1

        scorelines[f"{match.home_goals}-{match.away_goals}"] = (
            scorelines.get(f"{match.home_goals}-{match.away_goals}", 0) + 1)

        total_possession = (match.home.possession_minutes +
                            match.away.possession_minutes)
        possession_total += (match.home.possession_minutes /
                             total_possession * 100)

    print(f"\n{trials} matches simulated: {home_name} vs {away_name}")
    print(f"Wins: {home_name} {home_wins},  Draws {draws},  "
          f"{away_name} {away_wins}")
    print(f"Average goals per match: {total_goals / trials:.2f}")
    print(f"Average possession: {home_name} {possession_total / trials:.1f}%")
    print("Most common scorelines:")
    for score, count in sorted(scorelines.items(),
                               key=lambda kv: -kv[1])[:6]:
        print(f"  {score}: {count}")


# -----------------------------------------------------------------------
# real-time front end
# -----------------------------------------------------------------------

def main():
    headless = "--headless" in sys.argv
    trials = None
    for arg in sys.argv[1:]:
        if arg == "--trials":
            continue
        if arg.startswith("--trials="):
            trials = int(arg.split("=", 1)[1])
        elif arg.isdigit() and trials is None:
            trials = int(arg)

    if headless:
        run_headless()
        return
    if trials is not None:
        run_trials(trials)
        return

    pygame.init()
    match = create_match()
    screen = make_window(match)
    renderer = Renderer(match, screen)
    clock = pygame.time.Clock()

    # accumulate real time so we call match.update() TICKS_PER_SECOND
    # times a second, independent of the render frame rate
    tick_interval_ms = 1000 / TICKS_PER_SECOND
    accumulator = 0.0
    speed = 1.0

    running = True
    state = STATE_PLAYING
    paused = False
    goal_timer = 0
    halftime_timer = 0

    prev_score = (match.home_goals, match.away_goals)

    while running:
        dt = clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE and state == STATE_PLAYING:
                    paused = not paused
                elif event.key in (pygame.K_KP_PLUS, pygame.K_EQUALS):
                    speed = min(4.0, speed + 0.5)
                elif event.key in (pygame.K_KP_MINUS, pygame.K_MINUS):
                    speed = max(0.25, speed - 0.25)
                elif event.key == pygame.K_s:
                    renderer.show_stats = not renderer.show_stats
                elif state == STATE_HALFTIME:
                    state = STATE_PLAYING
                    paused = False
                    renderer.overlay = None
                elif state == STATE_FULLTIME:
                    running = False

        if state == STATE_PLAYING and not paused and not match.finished:
            accumulator += dt * speed
            while accumulator >= tick_interval_ms:
                match.update()
                accumulator -= tick_interval_ms

            if match.finished:
                state = STATE_FULLTIME
                renderer.show_fulltime(match.home_goals, match.away_goals,
                                       match.home.name, match.away.name)
            elif match.half_time:
                match.half_time = False
                prev_score = (match.home_goals, match.away_goals)
                state = STATE_HALFTIME
                halftime_timer = HALFTIME_FRAMES
                renderer.show_halftime(match.home_goals, match.away_goals,
                                       match.home.name, match.away.name)
            else:
                cur_score = (match.home_goals, match.away_goals)
                if cur_score != prev_score:
                    prev_score = cur_score
                    state = STATE_GOAL
                    goal_timer = GOAL_DISPLAY_FRAMES
                    goal_line = next(
                        (line for line in reversed(match.commentary_log)
                         if "GOAL!" in line),
                        "GOAL!",
                    )
                    renderer.show_goal(goal_line)

        elif state == STATE_GOAL:
            goal_timer -= 1
            if goal_timer <= 0:
                state = STATE_PLAYING

        elif state == STATE_HALFTIME:
            halftime_timer -= 1
            if halftime_timer <= 0:
                state = STATE_PLAYING
                renderer.overlay = None

        renderer.draw()
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
