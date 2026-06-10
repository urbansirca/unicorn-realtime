"""SSVEP Snake — pygame.

What this shows
---------------
A complete SSVEP-driven game. Four flickering targets (UP / DOWN / LEFT /
RIGHT) are rendered *inside* the game window at the same frequencies the
dashboard's CCA classifier is configured to detect — so you look at the
game, not the dashboard.

This is the canonical SSVEP application pattern:
    continuous classifier output  →  discrete control event
The SDK's `on_ssvep_select` only fires on a *change* of predicted
frequency, so each direction change is a single event — perfect for a
discrete game like Snake.

Setup
-----
1. Start the dashboard backend:        python server.py
2. (Optional, no headset)              python unicorn2lsl_sim.py
3. (You don't need to open the dashboard frontend — but it's useful for
    sanity-checking signal quality before playing.)
4. Install pygame:                     pip install pygame
5. Run:                                python examples/ssvep_snake.py

The CCA classifier on the backend runs continuously regardless of which
dashboard tab is open, so this app is fully self-contained.

Try this
--------
- Lower `INITIAL_PERIOD_MS` for a faster game (snake moves quicker).
- Add a second food type worth 5 points that disappears after N seconds.
- Replace Snake with Pong, Tetris-rotation control, or a 4-way puzzle.
- Use `bci.cognitive['engagement']` to dim the targets when you blink/
  daydream — turn focus into a gameplay mechanic.
"""
import pathlib
import random
import sys
import time

# Make `bci_client` importable when run directly from the repo.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

try:
    import pygame
except ImportError:
    print("pygame not installed. Run:  pip install pygame")
    sys.exit(1)

from bci_client import BCIClient


# Window layout: 600x600 with a 400x400 play area centered, leaving 100 px
# borders on each side. Flickering targets live in the borders.
W = H = 600
PLAY = 400
GRID = 20                              # cells per side of the play area
CELL = PLAY // GRID
PLAY_X0 = (W - PLAY) // 2              # left edge of play area
PLAY_Y0 = (H - PLAY) // 2

# Frequencies must match the dashboard's SSVEP defaults (config.py
# SSVEPConfig.freqs). Rebind on the dashboard if you want different freqs.
TARGETS = {
    "UP":    {"freq": 7.5,  "rect": (W // 2 - 60, 10,      120, 80)},
    "DOWN":  {"freq": 8.57, "rect": (W // 2 - 60, H - 90,  120, 80)},
    "LEFT":  {"freq": 12.0, "rect": (10,          H // 2 - 60, 80, 120)},
    "RIGHT": {"freq": 10.0, "rect": (W - 90,      H // 2 - 60, 80, 120)},
}
DIRECTION_VECTORS = {
    "UP":    (0, -1),
    "DOWN":  (0, 1),
    "LEFT":  (-1, 0),
    "RIGHT": (1, 0),
}

INITIAL_PERIOD_MS = 250                # snake step every N ms
SPEEDUP_PER_FOOD = 8                   # ms shaved per food eaten


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("SSVEP Snake")
    font = pygame.font.SysFont("monospace", 16)
    big_font = pygame.font.SysFont("monospace", 32, bold=True)
    clock = pygame.time.Clock()

    # State mutated by the WS callback (BCI thread) and read by the main
    # game loop. The only shared field is "intended_direction"; the game
    # commits it on the next tick (so 180° reversals are rejected naturally).
    shared = {"intended_direction": "RIGHT", "last_signal_freq": None}

    bci = BCIClient()

    @bci.on_ssvep_select
    def on_select(freq: float) -> None:
        for name, t in TARGETS.items():
            if abs(t["freq"] - freq) < 0.1:
                shared["intended_direction"] = name
                shared["last_signal_freq"] = freq
                return

    bci.start()

    # ---- game state -------------------------------------------------------
    snake: list[tuple[int, int]] = [(GRID // 2, GRID // 2)]
    direction = "RIGHT"
    food = _spawn_food(snake)
    period_ms = INITIAL_PERIOD_MS
    last_step = pygame.time.get_ticks()
    score = 0
    game_over = False

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                if ev.key == pygame.K_SPACE and game_over:
                    snake = [(GRID // 2, GRID // 2)]
                    direction = "RIGHT"
                    food = _spawn_food(snake)
                    period_ms = INITIAL_PERIOD_MS
                    score = 0
                    game_over = False
                # Keyboard fallback so you can demo without a headset.
                key_map = {
                    pygame.K_UP: "UP", pygame.K_DOWN: "DOWN",
                    pygame.K_LEFT: "LEFT", pygame.K_RIGHT: "RIGHT",
                }
                if ev.key in key_map:
                    shared["intended_direction"] = key_map[ev.key]

        now = pygame.time.get_ticks()
        if not game_over and now - last_step >= period_ms:
            last_step = now
            # Apply intended direction, but reject 180° reversal.
            nxt = shared["intended_direction"]
            if _opposite(nxt) != direction:
                direction = nxt
            dx, dy = DIRECTION_VECTORS[direction]
            head_x, head_y = snake[0]
            new_head = (head_x + dx, head_y + dy)

            if (new_head[0] < 0 or new_head[0] >= GRID
                or new_head[1] < 0 or new_head[1] >= GRID
                or new_head in snake):
                game_over = True
            else:
                snake.insert(0, new_head)
                if new_head == food:
                    score += 1
                    period_ms = max(60, period_ms - SPEEDUP_PER_FOOD)
                    food = _spawn_food(snake)
                else:
                    snake.pop()

        # ---- render -------------------------------------------------------
        screen.fill((14, 16, 24))
        _draw_play_area(screen)
        _draw_food(screen, food)
        _draw_snake(screen, snake)
        _draw_flickering_targets(screen, font)
        _draw_hud(screen, font, big_font, score, direction,
                  shared["last_signal_freq"], game_over)

        pygame.display.flip()
        clock.tick(60)

    bci.stop()
    pygame.quit()


# ---- rendering helpers -----------------------------------------------------

def _draw_play_area(screen) -> None:
    pygame.draw.rect(
        screen, (28, 30, 42),
        (PLAY_X0 - 4, PLAY_Y0 - 4, PLAY + 8, PLAY + 8),
        border_radius=6,
    )
    pygame.draw.rect(
        screen, (20, 22, 32),
        (PLAY_X0, PLAY_Y0, PLAY, PLAY),
    )


def _draw_food(screen, food: tuple[int, int]) -> None:
    cx = PLAY_X0 + food[0] * CELL + CELL // 2
    cy = PLAY_Y0 + food[1] * CELL + CELL // 2
    pygame.draw.circle(screen, (255, 140, 100), (cx, cy), CELL // 2 - 2)


def _draw_snake(screen, snake: list[tuple[int, int]]) -> None:
    for i, (x, y) in enumerate(snake):
        color = (180, 220, 255) if i == 0 else (110, 168, 255)
        pygame.draw.rect(
            screen, color,
            (PLAY_X0 + x * CELL + 1, PLAY_Y0 + y * CELL + 1, CELL - 2, CELL - 2),
            border_radius=3,
        )


def _draw_flickering_targets(screen, font) -> None:
    """Time-based square-wave flicker — stable freq independent of FPS."""
    t = time.monotonic()
    for name, target in TARGETS.items():
        phase = (t * target["freq"]) % 1
        on = phase < 0.5
        color = (250, 252, 255) if on else (40, 44, 58)
        x, y, w, h = target["rect"]
        pygame.draw.rect(screen, color, (x, y, w, h), border_radius=8)
        label_color = (14, 16, 24) if on else (138, 144, 160)
        label = font.render(f"{name}  {target['freq']:.2f} Hz", True, label_color)
        screen.blit(label, label.get_rect(center=(x + w // 2, y + h // 2)))


def _draw_hud(screen, font, big_font, score, direction, last_freq, game_over) -> None:
    score_txt = font.render(f"score {score}", True, (216, 218, 229))
    screen.blit(score_txt, (PLAY_X0, PLAY_Y0 - 24))
    dir_txt = font.render(f"dir {direction}", True, (138, 144, 160))
    screen.blit(dir_txt, (PLAY_X0 + 80, PLAY_Y0 - 24))
    if last_freq is not None:
        freq_txt = font.render(f"last SSVEP {last_freq:.2f} Hz",
                               True, (107, 211, 148))
        screen.blit(freq_txt, (PLAY_X0 + PLAY - 180, PLAY_Y0 - 24))
    if game_over:
        msg = big_font.render("GAME OVER", True, (255, 204, 102))
        screen.blit(msg, msg.get_rect(center=(W // 2, H // 2 - 12)))
        sub = font.render("space to restart", True, (138, 144, 160))
        screen.blit(sub, sub.get_rect(center=(W // 2, H // 2 + 18)))


# ---- game helpers ----------------------------------------------------------

def _spawn_food(snake: list[tuple[int, int]]) -> tuple[int, int]:
    while True:
        cell = (random.randrange(GRID), random.randrange(GRID))
        if cell not in snake:
            return cell


def _opposite(direction: str) -> str:
    return {"UP": "DOWN", "DOWN": "UP",
            "LEFT": "RIGHT", "RIGHT": "LEFT"}[direction]


if __name__ == "__main__":
    main()
