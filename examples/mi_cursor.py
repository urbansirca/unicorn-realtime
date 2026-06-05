"""MI cursor demo — pygame.

What this shows
---------------
Motor Imagery is *continuous* and *direction-coded*: imagining left-hand
movement vs right-hand movement produces distinguishable EEG patterns.
This demo lets you nudge a cursor left/right with your thoughts.

The SDK fires `on_mi_class` only when the gated class CHANGES — so each
imagery period results in a single velocity update, not 10/sec spam.

Setup
-----
1. Start the dashboard backend:        python server.py
2. Open the dashboard:                 http://localhost:5173
3. (No headset?) start the simulator:  python unicorn2lsl_sim.py
4. Calibrate MI:                       open "MI Calibrate" tab, run a
                                       calibration (smoke test = 3
                                       trials per class to start).
5. Switch preset to riemann_clean:     "Motor Imagery" tab, select
                                       riemann_clean from the presets.
                                       Recommended: enable smoothing.
6. Install pygame in this venv:        pip install pygame
7. Run this:                           python examples/mi_cursor.py

Try this
--------
- Replace the cursor with a 2D character that moves left/right.
- Add an "action" trigger when the user holds left or right for >2 s.
- Use `bci.cognitive["engagement"]` to slow the cursor when distracted.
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


W, H = 800, 240
SPEED = 6   # pixels per frame at full speed


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("MI cursor — left/right imagery")
    font = pygame.font.SysFont("monospace", 18)
    clock = pygame.time.Clock()

    # Shared state mutated by the WS callback, read by the render loop.
    # Pygame draws from the main thread; the SDK fires callbacks from its
    # WS thread. A plain dict is fine here because each field is written by
    # exactly one writer (callback) and read by exactly one reader (loop).
    state = {"x": W // 2, "vx": 0, "label": "—"}

    bci = BCIClient()

    @bci.on_mi_class
    def on_mi(label: str, probs: list[float]) -> None:
        state["label"] = label
        if label == "left":
            state["vx"] = -SPEED
        elif label == "right":
            state["vx"] = SPEED
        else:
            state["vx"] = 0

    bci.start()

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                running = False

        state["x"] = max(20, min(W - 20, state["x"] + state["vx"]))

        screen.fill((20, 22, 30))
        # Center line
        pygame.draw.line(screen, (60, 64, 80), (W // 2, 0), (W // 2, H), 1)
        # Cursor
        pygame.draw.circle(screen, (180, 200, 255), (state["x"], H // 2), 18)
        # Status text
        txt = font.render(f"MI: {state['label']}", True, (138, 144, 160))
        screen.blit(txt, (12, 12))
        pygame.display.flip()
        clock.tick(60)

    bci.stop()
    pygame.quit()


if __name__ == "__main__":
    main()
