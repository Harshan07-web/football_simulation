"""Entry point. Owns the Pygame window and the game loop only —
all football logic lives in match_sim.py, all drawing lives in
renderer.py."""

import pygame

from match_sim import create_match
from renderer import Renderer, MARGIN, SCALE, HUD_HEIGHT

FPS = 30

# ticks (Match.tick() calls) per real second — this is what controls
# how fast the match plays out. TICKS_PER_MINUTE ticks = 1 sim minute.
TICKS_PER_SECOND = 2


def make_window(match):
    width = match.pitch.length * SCALE + MARGIN * 2
    height = match.pitch.width * SCALE + MARGIN * 2 + HUD_HEIGHT
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption(f"{match.home.name} vs {match.away.name}")
    return screen


def main():
    pygame.init()
    match = create_match()
    screen = make_window(match)
    renderer = Renderer(match, screen)
    clock = pygame.time.Clock()

    # accumulate real time so we call match.update() TICKS_PER_SECOND
    # times a second, independent of the render frame rate
    tick_interval_ms = 1000 / TICKS_PER_SECOND
    accumulator = 0.0

    running = True
    while running:
        dt = clock.tick(FPS)
        accumulator += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        while accumulator >= tick_interval_ms:
            match.update()
            accumulator -= tick_interval_ms

        renderer.draw()
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()