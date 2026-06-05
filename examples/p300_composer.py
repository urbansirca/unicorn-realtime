"""P300 phrase composer — tkinter.

What this shows
---------------
A complete P300 app that:
  1. Renders its own flashing targets (4 buttons in a 2×2 grid).
  2. Drives the backend's P300 pipeline directly via HTTP — no need to
     touch the dashboard's P300 tab during play.
  3. Chains selections across multiple rounds (subject → verb → object)
     to compose a 3-word phrase.

This is the canonical P300 application pattern:
    discrete event  →  multi-step state machine
P300 is unlike SSVEP/MI: you don't get a continuous stream of class
labels, you get one selection per "round" of flashes. To string
selections together into something useful (a speller, a menu, a
phrase), you build a state machine on top of the SDK.

Setup
-----
1. Start the dashboard backend:        python server.py
2. Open the dashboard:                 http://localhost:5173
3. (No headset?) start the simulator:  python unicorn2lsl_sim.py
4. Calibrate P300:                     "P300" tab → "Start calibration"
                                       (smoke test = 1 trial/target first).
5. Run this script:                    python examples/p300_composer.py

IMPORTANT: do NOT click "Start selection" on the dashboard while this
app is running — both clients would post flashes, doubling the rate.
This app drives the selection itself.

Try this
--------
- Replace ROUNDS with your own vocabulary (emoji palette, smart-home
  rooms, restaurant menu).
- Add a confirmation round after each selection ("did you mean X?").
- Auto-advance to the next round instead of requiring a button click.
- Build a 2-level menu: round 1 picks a category, round 2 picks the
  item within that category (lazy-load the options on the fly).
- POST the composed phrase to a webhook, log to a CSV, or render as
  TTS.
"""
import json
import pathlib
import random
import sys
import threading
import urllib.request

# Make `bci_client` importable when run directly from the repo.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

try:
    import tkinter as tk
except ImportError:
    # tkinter is stdlib but Homebrew's python ships without it. The brew
    # formula is version-specific: python-tk@3.12, python-tk@3.13, etc.
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    print("tkinter not available.")
    print(f"  macOS (Homebrew):  brew install python-tk@{py_ver}")
    print(f"  Ubuntu/Debian:     sudo apt install python3-tk")
    sys.exit(1)

from bci_client import BCIClient


API = "http://127.0.0.1:8000"
N_TARGETS = 4
ROUNDS_PER_SELECTION = 5                   # each button flashes this many times per round
TOTAL_FLASHES = ROUNDS_PER_SELECTION * N_TARGETS
FLASH_ON_MS = 100
FLASH_PERIOD_MS = 250                      # stim-to-stim interval
ADVANCE_DELAY_MS = 1500                    # pause after a selection before next round

# Each round = (question shown above the grid, list of 4 options).
# Top-left = index 0, top-right = 1, bottom-left = 2, bottom-right = 3.
ROUNDS = [
    ("Choose a subject", ["I", "You", "We", "They"]),
    ("Choose a verb",    ["want", "need", "have", "found"]),
    ("Choose an object", ["coffee", "help", "answers", "the way"]),
]

# Palette
BG          = "#0e1018"
PANEL       = "#1a1d28"
BORDER      = "#2a2e3c"
TEXT        = "#d8dae5"
DIM         = "#8a90a0"
GOOD        = "#6bd394"
WARN        = "#ffcc66"
FLASH_BG    = "#fafbff"
FLASH_FG    = "#14161e"


class ComposerApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("P300 phrase composer")
        self.root.configure(bg=BG)
        self.root.geometry("520x600")

        self.round_idx = 0
        self.chosen: list[str] = []
        # `posted` is what THIS client has sent; `active` is the run-loop guard.
        self.flash_state = {"deck": [], "posted": 0, "active": False}
        self.button_frames: list[tk.Frame] = []
        self.button_labels: list[tk.Label] = []

        self._build_ui()
        self._render_round()

        # SDK runs in a background thread; marshal callbacks back into the
        # tkinter main loop with `root.after(0, ...)`.
        self.bci = BCIClient()
        self.bci.on_p300_select(self._on_p300_select)
        self.bci.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---- layout -----------------------------------------------------------
    def _build_ui(self) -> None:
        title = tk.Label(
            self.root, text="P300 phrase composer",
            bg=BG, fg=TEXT, font=("Helvetica", 18, "bold"),
        )
        title.pack(pady=(20, 4))

        self.status_var = tk.StringVar(value="")
        tk.Label(
            self.root, textvariable=self.status_var,
            bg=BG, fg=DIM, font=("Helvetica", 12),
        ).pack(pady=(0, 16))

        grid = tk.Frame(self.root, bg=BG)
        grid.pack()
        for i in range(N_TARGETS):
            row, col = i // 2, i % 2
            frame = tk.Frame(
                grid, width=200, height=110,
                bg=PANEL, highlightbackground=BORDER, highlightthickness=2,
            )
            frame.grid(row=row, column=col, padx=8, pady=8)
            frame.pack_propagate(False)
            label = tk.Label(
                frame, text="—",
                bg=PANEL, fg=TEXT, font=("Helvetica", 22, "bold"),
            )
            label.pack(expand=True)
            self.button_frames.append(frame)
            self.button_labels.append(label)

        controls = tk.Frame(self.root, bg=BG)
        controls.pack(pady=(20, 8))
        self.start_btn = tk.Button(
            controls, text="Start selection",
            font=("Helvetica", 13),
            command=self._start_round,
        )
        self.start_btn.pack(side="left", padx=6)
        tk.Button(
            controls, text="Reset",
            font=("Helvetica", 13),
            command=self._reset,
        ).pack(side="left", padx=6)

        tk.Label(
            self.root, text="composed",
            bg=BG, fg=DIM, font=("Helvetica", 10),
        ).pack(pady=(24, 0))
        self.composed_var = tk.StringVar(value="—")
        tk.Label(
            self.root, textvariable=self.composed_var,
            bg=BG, fg=GOOD, font=("Helvetica", 18, "bold"),
        ).pack()

    # ---- round / selection lifecycle --------------------------------------
    def _render_round(self) -> None:
        question, options = ROUNDS[self.round_idx]
        self.status_var.set(f"round {self.round_idx + 1}/{len(ROUNDS)} — {question}")
        for i, label in enumerate(self.button_labels):
            label.config(text=options[i])
        for frame in self.button_frames:
            frame.config(highlightbackground=BORDER)

    def _start_round(self) -> None:
        if self.flash_state["active"]:
            return
        result = _post(f"{API}/p300/run/start", {"rounds": ROUNDS_PER_SELECTION})
        if not result or not result.get("ok"):
            err = (result or {}).get("error", "backend not reachable")
            self.status_var.set(f"could not start: {err}")
            return
        self.flash_state["active"] = True
        self.flash_state["posted"] = 0
        self.flash_state["deck"] = []
        self.start_btn.config(state="disabled")
        self.status_var.set(
            f"round {self.round_idx + 1}/{len(ROUNDS)} — focus on your target")
        self.root.after(FLASH_PERIOD_MS, self._flash_tick)

    def _flash_tick(self) -> None:
        """Drive one flash. Re-schedules itself until TOTAL_FLASHES are sent,
        then waits for the backend to fire the P300 selection event."""
        if not self.flash_state["active"]:
            return
        if self.flash_state["posted"] >= TOTAL_FLASHES:
            return
        # Refill the deck once per round (each target exactly once per round).
        if not self.flash_state["deck"]:
            deck = list(range(N_TARGETS))
            random.shuffle(deck)
            self.flash_state["deck"] = deck

        target = self.flash_state["deck"].pop()
        self._visual_flash(target)
        # POST off the UI thread so a slow backend can't freeze rendering.
        threading.Thread(
            target=_post,
            args=(f"{API}/p300/stim", {"target_id": target}),
            daemon=True,
        ).start()
        self.flash_state["posted"] += 1
        self.root.after(FLASH_PERIOD_MS, self._flash_tick)

    def _visual_flash(self, idx: int) -> None:
        frame = self.button_frames[idx]
        label = self.button_labels[idx]
        frame.config(bg=FLASH_BG)
        label.config(bg=FLASH_BG, fg=FLASH_FG)
        self.root.after(FLASH_ON_MS, lambda: self._flash_off(idx))

    def _flash_off(self, idx: int) -> None:
        frame = self.button_frames[idx]
        label = self.button_labels[idx]
        frame.config(bg=PANEL)
        label.config(bg=PANEL, fg=TEXT)

    def _on_p300_select(self, target_id: int) -> None:
        # WS thread — schedule onto the main tkinter loop.
        self.root.after(0, lambda: self._handle_selection(target_id))

    def _handle_selection(self, target_id: int) -> None:
        if not (0 <= target_id < N_TARGETS):
            return
        question, options = ROUNDS[self.round_idx]
        chosen_word = options[target_id]
        self.chosen.append(chosen_word)
        self.flash_state["active"] = False

        # Highlight the chosen tile.
        self.button_frames[target_id].config(highlightbackground=GOOD)
        self.composed_var.set(" ".join(self.chosen))
        self.round_idx += 1

        if self.round_idx >= len(ROUNDS):
            self.status_var.set(f"done — \"{' '.join(self.chosen)}\"")
            self.start_btn.config(state="normal", text="Start over")
            self.start_btn.config(command=self._reset)
        else:
            self.status_var.set(f"got '{chosen_word}' — next round in a moment…")
            self.root.after(ADVANCE_DELAY_MS, self._advance_round)

    def _advance_round(self) -> None:
        self._render_round()
        self.start_btn.config(state="normal")

    def _reset(self) -> None:
        # Stop any in-progress run on the backend.
        threading.Thread(
            target=_post, args=(f"{API}/p300/run/stop", {}), daemon=True
        ).start()
        self.flash_state["active"] = False
        self.flash_state["posted"] = 0
        self.flash_state["deck"] = []
        self.round_idx = 0
        self.chosen = []
        self.composed_var.set("—")
        self.start_btn.config(
            state="normal", text="Start selection", command=self._start_round
        )
        self._render_round()

    def _on_close(self) -> None:
        self.bci.stop()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def _post(url: str, body: dict) -> dict | None:
    """Tiny stdlib HTTP POST so the example has no extra deps beyond what
    bci_client already needs."""
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = urllib.request.urlopen(req, timeout=2).read()
        return json.loads(resp.decode("utf-8"))
    except Exception as e:
        print(f"[p300_composer] POST {url} failed: {e}")
        return None


if __name__ == "__main__":
    ComposerApp().run()
