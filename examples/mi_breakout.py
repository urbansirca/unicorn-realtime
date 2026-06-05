"""MI Breakout — pygame.

What this shows
---------------
A complete MI-driven game. Motor Imagery is *continuous*: the classifier
keeps emitting predictions every ~1 s, gated by a margin filter. This
example uses MI as a paddle controller:

    left imagery  →  paddle goes left
    right imagery →  paddle goes right
    no class      →  paddle holds

The SDK's `on_mi_class` only fires on a *change*, so the paddle's
velocity is a piecewise-constant function of MI state changes — much
smoother than reacting to every frame.

Setup
-----
1. Start the dashboard backend:        python server.py
2. Open the dashboard:                 http://localhost:5173
3. (No headset?) start the simulator:  python unicorn2lsl_sim.py
4. Calibrate MI:                       "MI Calibrate" tab, run a short
                                       calibration (3 trials/class is
                                       enough to test the wiring).
5. Switch preset to riemann_clean:     "Motor Imagery" tab.
                                       Enable smoothing — it's a game,
                                       you want stability over speed.
6. Install pygame:                     pip install pygame
7. Run:                                python examples/mi_breakout.py

Keyboard fallback: ← and → also move the paddle, so you can demo
without a headset or before the classifier is calibrated.

Try this
--------
- Use `bci.cognitive['engagement']` to slow the ball when you zone out
  (a "punishment for distraction" mechanic).
- Add power-ups that change which class controls which direction
  (forces relearning mid-game).
- Replace bricks with anything that respawns on a timer for an
  endless-mode variant.
"""
import pathlib
import sys

# Make `bci_client` importable when run directly from the repo.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

try:
    import pygame
except ImportError:
    print("pygame not installed. Run:  pip install pygame")
    sys.exit(1)

from bci_client import BCIClient


W, H = 800, 600

PADDLE_W, PADDLE_H = 110, 14
PADDLE_Y = H - 40
PADDLE_SPEED = 7

BALL_R = 8
BALL_SPEED = 6

BRICK_COLS = 10
BRICK_ROWS = 5
BRICK_GAP = 4
BRICK_TOP = 60
BRICK_AREA_LEFT = 40
BRICK_AREA_W = W - 2 * BRICK_AREA_LEFT
BRICK_W = (BRICK_AREA_W - (BRICK_COLS - 1) * BRICK_GAP) // BRICK_COLS
BRICK_H = 22

# Brick palette by row (top = warmest).
BRICK_COLORS = [
    (255, 140, 100),
    (255, 178, 102),
    (255, 215, 102),
    (140, 220, 178),
    (110, 168, 255),
]


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("MI Breakout — left/right imagery")
    font = pygame.font.SysFont("monospace", 16)
    big_font = pygame.font.SysFont("monospace", 36, bold=True)
    clock = pygame.time.Clock()

    # The BCI callback writes intended_dir; the main loop reads it and
    # updates the paddle's velocity. We also keep mi_label for the HUD.
    shared = {"intended_dir": 0, "mi_label": "—"}

    bci = BCIClient()

    @bci.on_mi_class
    def on_mi(label: str, probs: list[float]) -> None:
        shared["mi_label"] = label
        if label == "left":
            shared["intended_dir"] = -1
        elif label == "right":
            shared["intended_dir"] = 1
        else:
            shared["intended_dir"] = 0

    bci.start()

    # ---- game state -------------------------------------------------------
    paddle_x = (W - PADDLE_W) // 2
    ball_x, ball_y = W / 2, H / 2
    ball_vx, ball_vy = BALL_SPEED * 0.7, -BALL_SPEED * 0.7
    bricks = _spawn_bricks()
    score = 0
    lives = 3
    game_state = "playing"   # playing | won | lost
    keyboard_dir = 0

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                if ev.key == pygame.K_LEFT:  keyboard_dir = -1
                if ev.key == pygame.K_RIGHT: keyboard_dir = 1
                if ev.key == pygame.K_SPACE and game_state != "playing":
                    paddle_x = (W - PADDLE_W) // 2
                    ball_x, ball_y = W / 2, H / 2
                    ball_vx, ball_vy = BALL_SPEED * 0.7, -BALL_SPEED * 0.7
                    bricks = _spawn_bricks()
                    score = 0
                    lives = 3
                    game_state = "playing"
            if ev.type == pygame.KEYUP and ev.key in (pygame.K_LEFT, pygame.K_RIGHT):
                keyboard_dir = 0

        # ---- paddle update ------------------------------------------------
        # Keyboard input overrides MI when held — useful as a debug fallback.
        intended = keyboard_dir if keyboard_dir != 0 else shared["intended_dir"]
        paddle_x = max(0, min(W - PADDLE_W, paddle_x + intended * PADDLE_SPEED))

        # ---- ball update --------------------------------------------------
        if game_state == "playing":
            ball_x += ball_vx
            ball_y += ball_vy

            if ball_x - BALL_R <= 0:
                ball_x = BALL_R; ball_vx = abs(ball_vx)
            if ball_x + BALL_R >= W:
                ball_x = W - BALL_R; ball_vx = -abs(ball_vx)
            if ball_y - BALL_R <= 0:
                ball_y = BALL_R; ball_vy = abs(ball_vy)

            # Paddle collision (only when descending).
            if (ball_vy > 0
                and PADDLE_Y <= ball_y + BALL_R <= PADDLE_Y + PADDLE_H
                and paddle_x <= ball_x <= paddle_x + PADDLE_W):
                ball_vy = -abs(ball_vy)
                # Lateral influence: where on the paddle dictates the
                # outgoing angle. Gives the player meaningful agency.
                offset = (ball_x - (paddle_x + PADDLE_W / 2)) / (PADDLE_W / 2)
                ball_vx = offset * BALL_SPEED * 1.1

            # Brick collision.
            for brick in bricks:
                if brick["alive"] and _circle_rect_collide(
                    ball_x, ball_y, BALL_R,
                    brick["x"], brick["y"], BRICK_W, BRICK_H
                ):
                    brick["alive"] = False
                    score += 10
                    # Reflect on whichever axis we entered from.
                    if (ball_x < brick["x"] or ball_x > brick["x"] + BRICK_W):
                        ball_vx = -ball_vx
                    else:
                        ball_vy = -ball_vy
                    break

            if ball_y - BALL_R > H:
                lives -= 1
                if lives <= 0:
                    game_state = "lost"
                else:
                    ball_x, ball_y = W / 2, H / 2
                    ball_vx, ball_vy = BALL_SPEED * 0.7, -BALL_SPEED * 0.7

            if all(not b["alive"] for b in bricks):
                game_state = "won"

        # ---- render -------------------------------------------------------
        screen.fill((14, 16, 24))
        _draw_bricks(screen, bricks)
        _draw_paddle(screen, paddle_x)
        _draw_ball(screen, ball_x, ball_y)
        _draw_hud(screen, font, big_font,
                  score, lives, shared["mi_label"], game_state)

        pygame.display.flip()
        clock.tick(60)

    bci.stop()
    pygame.quit()


# ---- spawn / collision -----------------------------------------------------

def _spawn_bricks() -> list[dict]:
    out = []
    for row in range(BRICK_ROWS):
        for col in range(BRICK_COLS):
            x = BRICK_AREA_LEFT + col * (BRICK_W + BRICK_GAP)
            y = BRICK_TOP + row * (BRICK_H + BRICK_GAP)
            out.append({"x": x, "y": y, "color": BRICK_COLORS[row], "alive": True})
    return out


def _circle_rect_collide(cx, cy, r, rx, ry, rw, rh) -> bool:
    """Closest point on rect to circle center; collide if within radius."""
    nx = max(rx, min(cx, rx + rw))
    ny = max(ry, min(cy, ry + rh))
    return (cx - nx) ** 2 + (cy - ny) ** 2 <= r * r


# ---- rendering -------------------------------------------------------------

def _draw_bricks(screen, bricks) -> None:
    for b in bricks:
        if not b["alive"]:
            continue
        pygame.draw.rect(
            screen, b["color"],
            (b["x"], b["y"], BRICK_W, BRICK_H),
            border_radius=4,
        )


def _draw_paddle(screen, x) -> None:
    pygame.draw.rect(
        screen, (216, 218, 229),
        (x, PADDLE_Y, PADDLE_W, PADDLE_H),
        border_radius=4,
    )


def _draw_ball(screen, x, y) -> None:
    pygame.draw.circle(screen, (250, 252, 255), (int(x), int(y)), BALL_R)


def _draw_hud(screen, font, big_font, score, lives, mi_label, game_state) -> None:
    score_txt = font.render(f"score {score}", True, (216, 218, 229))
    lives_txt = font.render(f"lives {lives}", True, (216, 218, 229))
    mi_txt    = font.render(f"MI: {mi_label}", True, (138, 144, 160))
    screen.blit(score_txt, (20, 20))
    screen.blit(lives_txt, (140, 20))
    screen.blit(mi_txt, (W - 240, 20))
    if game_state == "won":
        msg = big_font.render("YOU WIN", True, (107, 211, 148))
        screen.blit(msg, msg.get_rect(center=(W // 2, H // 2 - 12)))
        sub = font.render("space to play again", True, (138, 144, 160))
        screen.blit(sub, sub.get_rect(center=(W // 2, H // 2 + 22)))
    elif game_state == "lost":
        msg = big_font.render("GAME OVER", True, (255, 140, 100))
        screen.blit(msg, msg.get_rect(center=(W // 2, H // 2 - 12)))
        sub = font.render("space to retry", True, (138, 144, 160))
        screen.blit(sub, sub.get_rect(center=(W // 2, H // 2 + 22)))


if __name__ == "__main__":
    main()
