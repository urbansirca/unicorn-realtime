# CLAUDE.md — building apps on this BCI platform

You are helping a hackathon participant write an app that responds to live
brain signals. The hard parts (EEG acquisition, cleaning, three classifiers,
calibration UI) are already built. **Your job is to help the participant
build a NEW APP on top — not to modify the backend.**

This file is your context. Read it before suggesting code.

---

## 0. Boundaries — read first

### You ARE building
- A new app, usually in `examples/<name>.py` or in a folder the participant
  picks (`apps/their_idea/`, etc.).
- This app subscribes to the BCI signal feed via the `bci_client` SDK and
  reacts to events (MI class changes, SSVEP frequency picks, P300
  selections).

### You are NOT touching, unless explicitly asked

These files keep the BCI working. Breaking them mid-hackathon is a recovery
problem the participant doesn't have time to debug.

| Don't touch | Why |
|---|---|
| `server.py`, `pipeline.py`, `app_state.py` | The backend — owns LSL, buffering, classifiers, state. |
| `modules/` | Signal processing internals (cleaning, MI, SSVEP, P300, persistence). |
| `bci_client/` | The SDK. Treat as a stable API. |
| `frontend/` | The dashboard (used as a debugger). |
| `weights/` | Calibration outputs. Deleting these forces a re-calibration. |

If the participant says "modify the backend to X" — confirm before doing it,
and prefer adding a NEW endpoint over changing existing ones.

### Don't suggest unnecessary deps
The platform's deps are already pinned in `requirements.txt`. For an app,
the participant only needs `bci_client` (already installed) plus whatever UI
toolkit they pick (`pygame`, `tkinter` (stdlib), or a React frontend).
Don't suggest `mne`, `pyriemann`, `torch`, etc. — the backend already
handles all the signal processing.

---

## 1. Quick start (run this once)

```bash
./setup.sh                # one-time: venv + pip + npm install
./start.sh                # boots simulator + backend + dashboard
```

That gives the participant:
- LSL signal source (simulator by default) running in the background
- Backend on `http://localhost:8000` (HTTP + WebSocket)
- Dashboard on `http://localhost:5173` (calibration + observability)

For real headset: `./start.sh --real`. For headless dev (no dashboard):
`./start.sh --no-frontend`.

The dashboard is the calibration tool AND a live signal-quality monitor —
the participant should leave it open in a browser tab.

---

## 2. Architecture in one diagram

```
EEG source              Backend (server.py, port 8000)             Two kinds of WS clients
─────────               ────────────────────────────────            ──────────────────────────
unicorn2lsl.py     ──►  pipeline_worker (background thread):    ──► Dashboard
unicorn2lsl_sim.py        LSL → 5s ring buffer                       (frontend/, React)
                          → cleaning (HP + ZapLine + IMU + ASR)      Calibration UI +
                          → bandpower + cognitive metrics             observability.
                          → SSVEP (CCA, continuous)                   *Always open during dev.*
                          → MI (Riemann / NeuroRVQ, continuous)
                          → P300 (LDA, event-driven)              ──► Participant app
                                                                       (THIS IS WHAT YOU BUILD)
                        HTTP /calibrate /mi /ssvep /p300                Subscribes via
                        WebSocket /ws  (10 Hz state snapshot)            bci_client.BCIClient.
```

The dashboard and the participant's app are **independent WS clients**.
They don't interfere with each other (with one P300 exception — see §10).

### Settings are global — the dashboard and your app share one backend

**Critical:** everything in the dashboard's UI mutates the same backend
state that the participant's app reads. There is one backend, one
`AppState`, one inference loop. The dashboard is just another WS+HTTP
client. Implications:

- If the participant moves the SSVEP threshold slider on the dashboard,
  the next `on_ssvep_select` event in their app will reflect the new
  threshold within ~1 second (one inference tick).
- If they switch the active MI preset from `ku_mi` to `riemann_clean` on
  the dashboard, their app's `on_mi_class` callback starts firing
  `'left'/'right'/'none'` instead of `'left'/'right'`.
- If they enable MI smoothing on the dashboard, their app sees fewer
  spurious class changes.
- There is no per-client configuration. Settings that the participant
  changes from inside their app code (by POSTing to `/mi/settings`,
  `/ssvep/threshold`, etc.) will also affect the dashboard's display.
- All settings persist to disk (`weights/state.json`) — see §11. So
  these changes survive a backend restart.

Settings that are shared:

| Setting | Where the dashboard sets it | Read by |
|---|---|---|
| `ssvep.threshold` | SSVEP tab slider | Every inference tick |
| `ssvep.window_s` | SSVEP tab buttons | Every inference tick |
| `ssvep.freqs` | (compiled-in, not UI-mutable) | Worker startup only |
| `mi.smooth`, `mi.ema_alpha`, `mi.gate_margin` | MI tab | Every inference tick |
| `model_holder.preset` (active MI classifier) | MI tab dropdown | Every inference tick |
| Baseline (cognitive z-score mean/std) | Calibrate tab | Every inference tick |
| ASR cleaning fit | Calibrate tab | Every inference tick |
| MI / P300 classifier weights | MI Calibrate / P300 tabs | Loaded at worker start; can be hot-swapped via `POST /mi/preset` |

**Practical guidance for the participant's app**: don't change settings
from your app unless you really need to. Treat the dashboard as the
"settings panel" and your app as a read-only consumer of events. If the
participant complains "my app's events stopped firing," check that they
didn't crank the dashboard threshold up to 0.9 or disable MI smoothing
mid-session.

---

## 3. The SDK — the only API you need

The participant's app talks to the backend through `bci_client.BCIClient`.
It connects to the WS, runs in a background thread, and converts the
10 Hz state snapshots into edge-triggered events.

### Event callbacks (register once, fire many times)

```python
from bci_client import BCIClient

bci = BCIClient()   # defaults to ws://127.0.0.1:8000/ws

@bci.on_mi_class
def handle(label: str, probs: list[float]) -> None:
    # Fires when the gated MI class CHANGES.
    # `label` is one of the classifier's classes ('left', 'right', 'none',
    # depending on the loaded preset). `probs` is the full per-class
    # probability vector. Will NOT fire while the prediction is gated
    # (low-confidence) — gated periods produce no event.
    ...

@bci.on_ssvep_select
def handle(freq: float) -> None:
    # Fires when the predicted SSVEP frequency CHANGES (and is above the
    # CCA threshold). `freq` is the Hz value the user is attending to.
    ...

@bci.on_p300_select
def handle(target_id: int) -> None:
    # Fires once per completed P300 selection round (rising-edge into the
    # "done" phase). `target_id` is 0..N-1 (4 by default).
    ...

@bci.on_frame
def handle(frame: dict) -> None:
    # Fires every WS frame (~10 Hz). `frame` is the raw WS JSON dict.
    # Use this if you want everything (EEG samples, bandpower, cognitive).
    ...

@bci.on_bandpower
def handle(bp: dict) -> None:
    # Every frame. bp = {"delta": [8 channels], "theta": [...], "alpha": [...],
    #                    "beta": [...], "gamma": [...]}
    ...

@bci.on_cognitive
def handle(cog: dict) -> None:
    # Every frame. cog = {"engagement": float, "theta_beta_frontal": float,
    #                     "cognitive_load": float, "posterior_alpha": float}
    ...
```

### Lifecycle

```python
bci.start()   # background thread, returns immediately. Use in pygame/tk/etc.
bci.run()     # start() + block until Ctrl-C. Use in terminal scripts.
bci.stop()    # graceful shutdown.
```

### Polling-style access (for when you want current state, not events)

```python
bci.latest_frame   # dict | None — the most recent raw WS frame
bci.mi_class       # str | None  — current MI class (None when gated)
bci.ssvep_freq     # float | None — current SSVEP freq (None when below threshold)
bci.cognitive      # dict | None  — latest cognitive metrics
bci.bandpower      # dict | None  — latest bandpower per channel
```

Reading these is non-blocking and thread-safe. Useful in pygame's render
loop where you just want "what's the current state right now."

### Threading model — IMPORTANT

Callbacks run in the SDK's WebSocket thread, NOT the main thread. For:
- **pygame**: have the callback write to a shared dict; have the render
  loop read from it. (See `examples/mi_breakout.py`.)
- **tkinter**: marshal back to the main thread with `root.after(0, lambda: ...)`.
  (See `examples/p300_composer.py`.)
- **Plain terminal scripts**: print or do small work directly in the
  callback — no marshaling needed.

Don't do long-running work (HTTP calls, file IO) inside a callback. Push
the work to another thread or queue it.

---

## 4. WebSocket frame shape (for React/JS apps)

If the participant is building a web app (and NOT using the Python SDK),
connect to `ws://localhost:8000/ws` directly. The server emits a JSON
snapshot at ~10 Hz with this shape:

```ts
type Frame = {
  // EEG samples since the last frame (raw + cleaned). Drained on each tick.
  // Each sample is 8 floats (one per electrode).
  eeg_new: number[][];
  eeg_clean_new: number[][];

  // Continuous classifier outputs (always present once buffer is primed).
  mi: {
    class: string;       // current MI label
    probs: number[];     // per-class probabilities
    preset: string;      // active classifier preset (e.g. "riemann_clean")
    classes: string[];   // class names
    gated: boolean;      // true => low-confidence, ignore `class`
  } | null;

  ssvep: {
    freqs: number[];           // target frequencies
    corrs: number[];           // per-target CCA correlation
    predicted_freq: number | null;  // null = below threshold
    max_corr: number;
  } | null;

  // Discrete P300 selection state. Selection done = phase === "done"
  // with selected_target set.
  p300_run: {
    active: boolean;
    phase: "idle" | "flashing" | "done";
    flashes_received: number;
    flashes_per_selection: number;
    n_targets: number;
    selected_target: number | null;
    scores: number[];     // running per-target LDA scores during flashing
  };

  // Continuous metrics.
  bandpower: { delta: number[]; theta: number[]; alpha: number[];
               beta: number[]; gamma: number[] } | null;
  cognitive: { engagement: number; theta_beta_frontal: number;
               cognitive_load: number; posterior_alpha: number } | null;
  cognitive_z: Record<string, number> | null;  // z-scored if baseline is set

  // Metadata.
  electrodes: string[];   // ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
  fs: number;             // 250
  n_eeg: number;          // 8
  status: { battery: number | null; samples_seen: number;
            connected: boolean; stream_name: string | null };

  // Calibration state (mostly relevant for the dashboard's UI).
  calibration: { active: boolean; remaining_s: number; duration_s: number };
  asr_fitted: boolean;
  mi_cal: { ... };       // MI calibration progress
  p300_cal: { ... };     // P300 calibration progress
  baseline: { mean: ..., std: ... } | null;

  // Settings (read-only here; mutate via HTTP).
  mi_preset: string;
  mi_settings: { smooth: boolean };
  ssvep_window_s: number;
  ssvep_threshold: number;
};
```

For the exact full shape including calibration substates, see
`frontend/src/types.ts`. For a working React subscription pattern, see
`frontend/src/useStream.ts` or this snippet:

```tsx
import { useEffect, useState } from "react";

type Frame = any;  // see shape above

export function useBCI() {
  const [frame, setFrame] = useState<Frame | null>(null);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      ws = new WebSocket("ws://localhost:8000/ws");
      ws.onopen = () => setConnected(true);
      ws.onmessage = (e) => setFrame(JSON.parse(e.data));
      ws.onclose = () => {
        setConnected(false);
        retryTimer = setTimeout(connect, 2000);  // auto-reconnect
      };
    };
    connect();

    return () => {
      retryTimer && clearTimeout(retryTimer);
      ws?.close();
    };
  }, []);

  return { frame, connected };
}
```

Edge-detection (only react when X changes) is up to the app — the SDK's
Python wrapper does this automatically, but in JS you'll need a `useRef`
to track the previous value.

---

## 5. HTTP endpoints participants might call

Most HTTP endpoints are control-plane stuff for the dashboard. The
participant's app rarely needs them. The exceptions are P300 selection
control, since P300 is event-driven and apps drive selections.

### P300 — start/stop a selection round programmatically

```python
import urllib.request, json

# Start a selection: tells the backend to expect flashes for the next round.
req = urllib.request.Request(
    "http://localhost:8000/p300/run/start",
    data=json.dumps({"rounds": 5}).encode(),  # 5 rounds × 4 targets = 20 flashes
    headers={"Content-Type": "application/json"},
    method="POST",
)
urllib.request.urlopen(req).read()

# Post a flash event. Backend records arrival time and uses it to extract
# the post-stimulus EEG epoch. Call this on each visual flash from the app.
req = urllib.request.Request(
    "http://localhost:8000/p300/stim",
    data=json.dumps({"target_id": 2}).encode(),  # which target flashed
    headers={"Content-Type": "application/json"},
    method="POST",
)
urllib.request.urlopen(req).read()

# Stop early (optional).
urllib.request.urlopen(urllib.request.Request(
    "http://localhost:8000/p300/run/stop", data=b"", method="POST"
)).read()
```

The selection result arrives via `bci.on_p300_select`. See
`examples/p300_composer.py` for a complete flash-driving app.

### Settings (rarely changed from an app — the dashboard handles this)

- `POST /mi/settings`         `{smooth: bool}`
- `POST /mi/preset`           `{preset: "riemann_clean" | "riemann_raw" | "ku_mi" | "high_gamma"}`
- `POST /ssvep/window`        `{window_s: 1.0..4.0}`
- `POST /ssvep/threshold`     `{threshold: 0.0..1.0}`

**Remember (see §2): these settings are GLOBAL.** Posting to any of
these endpoints changes the backend state seen by every WS client,
including the dashboard. If the participant's app POSTs a new SSVEP
threshold, the dashboard's threshold slider will jump too. Treat the
dashboard as the canonical place to tweak settings; only POST from your
app if there's a specific reason to override.

Settings persist to disk (see §11) — calibrating once is enough.

---

## 6. Which modality to pick

This is the first design decision. It depends on the app's interaction
shape.

### SSVEP — "user picks one of N continuously, no calibration"
- **Output**: continuous; user's focused frequency, or null (no clear pick).
- **Calibration**: none. CCA works zero-shot.
- **Latency**: ~1 second (CCA window).
- **Good for**: directional control (4 directions), menu navigation,
  smart-home remote, anything with N discrete commands.
- **Constraint**: user must look at flickering targets. The targets must
  render at the dashboard's configured frequencies (default 7.5, 8.57,
  12.0, 20.0 Hz). The app can render these targets itself (see
  `examples/ssvep_snake.py`).
- **Edge case**: prolonged staring tires the user. Don't design apps
  requiring continuous focus for >30s.

#### How to render SSVEP flickering stimuli in your app

SSVEP works by detecting which frequency in the user's visual cortex
matches the flickering on screen. **The flicker frequencies your app
renders MUST match the frequencies the backend's CCA classifier is
configured for**, or the classifier won't see anything.

**The four frequencies (this is the contract):**

```
7.5 Hz    8.57 Hz    12.0 Hz    20.0 Hz
```

These are defined in [config.py](config.py) (`SSVEPConfig.freqs`) and
baked into the SSVEPClassifier at backend startup. They can be
overridden by editing `config.py` and restarting the backend, but they
are NOT mutable at runtime via the HTTP API. Treat them as constants
for the hackathon.

You don't have to use all four — render however many targets your app
needs (1, 2, 3, or 4), pick any subset of the frequencies above. The
CCA always evaluates all four against the EEG, but if you only render
some, the user can only attend to those.

**Timing requirement: use time-based square-wave flicker, NOT frame
counting.** Frame-rate jitter (vsync drops, dropped frames, browser
throttling) would distort the actual flicker frequency. Compute the
phase from wall-clock time so the *real* frequency stays exactly at
the target value:

```
phase = (current_time_seconds * target_freq_hz) % 1
on    = phase < 0.5    # ON for first half of cycle, OFF for second
```

This produces a square wave that is exactly `target_freq_hz` Hz no
matter how unstable your framerate is.

**Pygame template** (works with any of the pygame examples):

```python
import time, pygame

# Render one flickering square at (x, y, w, h) flickering at `freq` Hz.
def draw_flicker(screen, x, y, w, h, freq):
    phase = (time.monotonic() * freq) % 1
    on = phase < 0.5
    color = (250, 252, 255) if on else (40, 44, 58)
    pygame.draw.rect(screen, color, (x, y, w, h), border_radius=8)

# In your render loop, call draw_flicker once per target per frame:
while running:
    screen.fill((14, 16, 24))
    draw_flicker(screen, 50,  50,  120, 120, 7.5)    # top-left,  UP?
    draw_flicker(screen, 630, 50,  120, 120, 8.57)   # top-right, DOWN?
    draw_flicker(screen, 50,  430, 120, 120, 12.0)   # bot-left,  LEFT?
    draw_flicker(screen, 630, 430, 120, 120, 20.0)   # bot-right, RIGHT?
    # ... your game world ...
    pygame.display.flip()
    clock.tick(60)
```

See [`examples/ssvep_snake.py`](examples/ssvep_snake.py) for a complete
self-contained app using this pattern.

**HTML/CSS/JS template** (for browser-based apps):

```html
<style>
  .ssvep-target {
    width: 120px; height: 120px;
    background: #fafbff;
    border-radius: 8px;
  }
</style>

<div class="ssvep-target" id="t1" data-freq="7.5"></div>
<div class="ssvep-target" id="t2" data-freq="8.57"></div>
<div class="ssvep-target" id="t3" data-freq="12.0"></div>
<div class="ssvep-target" id="t4" data-freq="20.0"></div>

<script>
  const targets = document.querySelectorAll(".ssvep-target");
  function tick() {
    const t = performance.now() / 1000;
    for (const el of targets) {
      const freq = parseFloat(el.dataset.freq);
      const on = ((t * freq) % 1) < 0.5;
      el.style.opacity = on ? "1" : "0";
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
</script>
```

**React template** (same idea, using `requestAnimationFrame` from a
`useEffect`):

```tsx
function SSVEPTarget({ freq }: { freq: number }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let raf = 0;
    const loop = () => {
      if (ref.current) {
        const phase = ((performance.now() / 1000) * freq) % 1;
        ref.current.style.opacity = phase < 0.5 ? "1" : "0";
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [freq]);
  return <div ref={ref} className="ssvep-target" />;
}
```

The dashboard's `SSVEPPanel.tsx` uses this exact pattern — you can
crib it directly.

**What NOT to do:**

- **Don't flicker by toggling on every Nth frame.** A 60 FPS game
  rendering "on for 4 frames, off for 4 frames" only produces clean
  7.5 Hz if your framerate is *exactly* 60. It rarely is.
- **Don't flicker by changing other CSS than `opacity` or `background-
  color`.** Border / size / position changes trigger layout reflows
  and are slow.
- **Don't render the flicker inside a video element or inside an
  iframe.** Browser throttling on inactive frames will distort the
  frequency.
- **Don't pick frequencies your monitor's refresh rate can't render
  cleanly.** At 60 Hz, frequencies that divide 60 cleanly (7.5, 12,
  20) render perfectly; 8.57 Hz is slightly off but still works
  because we use time-based phase. At 75 or 144 Hz, all four work.

**Visual design tips for SSVEP targets:**

- High contrast (white-on-black or black-on-white) gives strong SSVEP
  responses. Subtle pastels do not.
- Larger targets (>2° of visual angle at the user's viewing distance,
  roughly 120-200 px on a typical monitor) work better than tiny ones.
- Place targets in the user's *peripheral* vision once they know
  where each one is — central fixation tires faster than peripheral.
- Label each target with what it does ("UP", "PLAY", etc.).

### MI — "user steers continuously left/right"
- **Output**: continuous; current class label (e.g. `left`/`right`/`none`),
  changing every ~1 s. Often gated by a margin filter.
- **Calibration**: required, ~3 minutes per session. Doesn't transfer
  reliably across sessions because brains drift.
- **Latency**: ~1 second per class update.
- **Good for**: continuous control (paddle, cursor, vehicle steering),
  binary decisions, anything with 2-3 classes.
- **Constraint**: MI is hard. Even with good calibration, accuracy is
  60-80%. Add smoothing (`POST /mi/settings {smooth: true}` — the
  dashboard does this) and design for ambiguity.

### P300 — "user picks one of N discretely"
- **Output**: discrete; one selection per round (after 5-20 flashes).
- **Calibration**: required, ~1 minute. Persists across sessions.
- **Latency**: 5-15 seconds per selection (depends on rounds_per_selection).
- **Good for**: menus, spellers, multi-step pickers, "click a button with
  your mind", anything where the user has time between actions.
- **Constraint**: needs visible flashing targets during selection. App
  must drive the flash schedule (or use the dashboard's P300 tab).

### Cognitive metrics — "use brain state as a modifier, not a control"
- **Output**: every frame, dict of `engagement`, `theta_beta_frontal`,
  `cognitive_load`, `posterior_alpha`.
- **Calibration**: a 30s baseline run (dashboard "Calibrate" tab) lets the
  backend produce z-scored values.
- **Good for**: secondary signals — a game that gets harder when engagement
  drops, music that slows when the user is tired, etc. NOT for control;
  these metrics are slow and noisy.

---

## 7. How to write a new app — three templates

### Template A — terminal/console (simplest)

```python
# my_app.py
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
# ↑ Required if this file is in examples/ or any subfolder. Adjust parent
# count if you put it deeper.

from bci_client import BCIClient

bci = BCIClient()

@bci.on_mi_class
def handle(label, probs):
    print(f"MI → {label}")

# (similar for on_ssvep_select, on_p300_select)

print("Ready. Ctrl-C to quit.")
bci.run()
```

### Template B — pygame (for games / visual apps)

```python
# my_game.py
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pygame
from bci_client import BCIClient

pygame.init()
screen = pygame.display.set_mode((800, 600))
clock = pygame.time.Clock()

# Shared dict: callback writes, render loop reads.
# Each field has exactly one writer and one reader — no lock needed.
shared = {"mi_label": "—"}

bci = BCIClient()

@bci.on_mi_class
def handle(label, probs):
    shared["mi_label"] = label

bci.start()   # background thread

running = True
while running:
    for ev in pygame.event.get():
        if ev.type == pygame.QUIT:
            running = False

    # ← read shared["mi_label"] here, update game state, draw, flip
    screen.fill((20, 22, 30))
    # ...
    pygame.display.flip()
    clock.tick(60)

bci.stop()
pygame.quit()
```

### Template C — React (for slick web demos)

Easiest path: copy `examples/web/index.html` and modify. Or use the
`useBCI` hook in §4 inside a Vite app:

```tsx
import { useBCI } from "./useBCI";

export function App() {
  const { frame, connected } = useBCI();
  if (!connected) return <p>Connecting…</p>;
  return (
    <div>
      <h1>MI: {frame?.mi?.class ?? "—"}</h1>
      <h2>SSVEP: {frame?.ssvep?.predicted_freq ?? "—"} Hz</h2>
    </div>
  );
}
```

For edge-triggered events in React, use `useEffect` with a `useRef` to
compare against the previous value:

```tsx
const prevMi = useRef<string | null>(null);
useEffect(() => {
  const cls = frame?.mi?.gated ? null : frame?.mi?.class ?? null;
  if (cls !== prevMi.current && cls != null) {
    console.log("MI fired:", cls);
    // your action here
  }
  prevMi.current = cls;
}, [frame]);
```

---

## 8. Working examples to fork

Two examples per modality. The *minimal* one is the smallest possible
demonstration. The *full app* is something to actually fork.

| File | Modality | Style | Complexity |
|---|---|---|---|
| `examples/ssvep_remote.py` | SSVEP | terminal | minimal |
| `examples/ssvep_snake.py` | SSVEP | pygame | full game (self-rendered flicker) |
| `examples/mi_cursor.py` | MI | pygame | minimal |
| `examples/mi_breakout.py` | MI | pygame | full game (paddle/ball/bricks) |
| `examples/p300_menu.py` | P300 | terminal | minimal |
| `examples/p300_composer.py` | P300 | tkinter | full app (drives its own flashes) |
| `examples/web/index.html` | all | browser | observability dashboard |

When the participant says "I want to build X", suggest forking the
closest match — modify in place rather than from scratch.

---

## 9. Calibration workflow (what the dashboard does)

The dashboard at `http://localhost:5173` is the calibration tool. Tell
the participant to do these BEFORE running their app:

1. **Connect the LSL stream** — happens automatically when `./start.sh` runs.
   The dashboard's status bar shows green when connected.

2. **Baseline calibration** (Calibrate tab) — 30 seconds. Produces:
   - Cognitive z-score baseline (for normalized engagement/etc.)
   - ASR cleaning subspace (improves signal quality for all classifiers).
   Required if the participant wants `cognitive_z` or good MI accuracy.

3. **Modality-specific calibration**:
   - SSVEP: nothing.
   - MI: "MI Calibrate" tab → "Start calibration". 3 trials/class is a
     smoke test, 10-20 trials/class is realistic. Then switch the active
     preset to `riemann_clean` in the "Motor Imagery" tab and enable
     smoothing.
   - P300: "P300" tab → "Start calibration". 1 trial/target is a smoke
     test, 2-3 trials/target is realistic.

Calibration outputs persist to disk (`weights/*.pkl`, `weights/state.json`).
After a backend restart, the most recent calibration is restored
automatically — see §11.

---

## 10. Gotchas

### P300 race condition
The dashboard's P300 tab and a P300 app (like `p300_composer.py`) both
POST to `/p300/stim` during selection. If both are in "flashing" mode at
once, they race and double the stimulus rate. **Pick one driver per
selection round.** Either close the dashboard's P300 tab before running
the app, or don't have the app drive selections.

### MI calibration drifts across sessions
Brains change. Electrode contact changes. Re-calibrate MI at the start
of each session (or each hour of continuous use). 3 minutes is well
spent. The dashboard's "MI Calibrate" UI tracks this — re-fitting just
overwrites the old weights.

### The simulator produces random noise
`unicorn2lsl_sim.py` outputs band-limited noise, not real EEG. All
classifiers will RUN — they'll produce predictions — but those
predictions won't be meaningful. Useful for verifying plumbing ("does
my app receive `on_mi_class` events?"), useless for testing accuracy.
For real testing, switch to the real headset (`./start.sh --real`).

### Callback threading
SDK callbacks fire in the WS thread. Don't:
- Block in callbacks (HTTP requests, file IO, sleeps)
- Update GUI directly from callbacks (pygame: write to shared dict;
  tkinter: marshal with `root.after(0, ...)`)
- Raise exceptions and assume the SDK will tell you — exceptions in
  callbacks are printed but don't crash the SDK (by design).

### Path issues when running examples
Each example file in `examples/` has a `sys.path.insert(...)` preamble
to make `from bci_client import BCIClient` work when run as
`python examples/foo.py`. If you copy an example to a new location,
adjust the `parent.parent` depth or use `pip install -e .` from the
repo root.

### Pygame on macOS + venv
Sometimes pygame's display fails to focus when launched from a venv'd
Python on macOS. Workaround: click the pygame window after it opens.

---

## 11. What persists across crashes

The backend saves user settings + calibration metadata + classifier
weights + ASR cleaning state to disk. After a backend restart, the
participant's calibration survives.

| State | File | Restored on startup? |
|---|---|---|
| MI classifier weights | `weights/riemann_mi_clean.pkl`, `riemann_mi_raw.pkl` | Yes |
| P300 classifier weights | `weights/p300_lda.pkl` | Yes |
| ASR cleaning state | `weights/asr_state.pkl` | Yes |
| User settings (MI smoothing, SSVEP threshold, etc.) | `weights/state.json` | Yes |
| Calibration metadata (CV accuracy, baseline z-scores) | `weights/state.json` | Yes |
| In-progress calibrations (mid-trial state) | — | No (just restart calibration) |

If something gets weird ("classifier behaving badly"), the participant
can reset:
- `POST /calibrate/reset` — wipes baseline + ASR.
- `POST /p300/calibrate/reset` — wipes P300 classifier.
- For MI, just re-run calibration; the new fit overwrites the old.

---

## 12. Common participant requests + how to handle them

### "Add a new command/action to the SSVEP example"
→ Edit `ACTIONS` dict at the top of `examples/ssvep_remote.py` or
`examples/ssvep_snake.py`. No backend changes.

### "Make the MI game faster/more responsive"
→ Adjust the smoothing EMA alpha higher (more reactive, more flickery)
via `POST /mi/settings`. Or disable smoothing entirely.

### "I want a P300 speller with the alphabet"
→ Adapt `examples/p300_composer.py` to a 2-step selection: round 1
picks letter group (A-G / H-N / O-T / U-Z / Space-Backspace), round 2
picks letter within group. 4-button paradigm, 2 rounds per letter.

### "I want to use brain signals to control [external service X]"
→ The SDK callback can call any Python code, including HTTP requests
(but spawn a thread so the WS doesn't block — see §3). Avoid hardcoded
secrets; use environment variables.

### "Add a new classifier / brain signal type"
→ This is a backend change. Confirm with the participant — it's a 2-hour
task, not a quick fork. Point them at how P300 was added: a `modules/foo.py`
file, an `api/foo.py` router, a state class in `app_state.py`, and a hook
in `pipeline.py`'s worker loop.

### "Make it work over the network / from another machine"
→ Update the WS URL: `BCIClient("ws://<backend-ip>:8000/ws")`. The
backend's CORS allows localhost only by default — also open
`server.py`'s CORS middleware to the additional origin if it's a
browser client.

### "Can I use this without a headset?"
→ Yes — `./start.sh` defaults to the simulator. All plumbing works;
classifier predictions are meaningless. Useful for app development.

---

## 13. File layout reference

```
unicorn-realtime/
├── CLAUDE.md             ← this file
├── setup.sh              ← one-time install
├── start.sh              ← boot everything
├── server.py             ← backend entry point [DON'T TOUCH]
├── pipeline.py           ← LSL → classifier worker thread [DON'T TOUCH]
├── app_state.py          ← shared mutable state + dataclasses [DON'T TOUCH]
├── config.py             ← timing/freq/electrode constants [DON'T TOUCH]
├── unicorn2lsl.py        ← real headset → LSL bridge
├── unicorn2lsl_sim.py    ← fake LSL signal source
├── requirements.txt
├── bci_client/           ← the participant-facing SDK
│   └── __init__.py       ← BCIClient class (your main tool)
├── modules/              ← classifier + cleaning internals [DON'T TOUCH]
│   ├── bandpower.py
│   ├── clean_pipeline.py
│   ├── mi.py
│   ├── riemann_mi.py
│   ├── ssvep.py
│   ├── p300.py
│   └── persistence.py
├── api/                  ← FastAPI routers [DON'T TOUCH]
│   ├── calibration.py
│   ├── mi.py
│   ├── p300.py
│   ├── ssvep.py
│   ├── stream.py         ← /ws endpoint
│   └── system.py
├── frontend/             ← React dashboard [DON'T TOUCH unless building React app]
│   └── src/types.ts      ← WS payload TypeScript types
├── examples/             ← apps to fork [EDIT FREELY]
│   ├── ssvep_remote.py
│   ├── ssvep_snake.py
│   ├── mi_cursor.py
│   ├── mi_breakout.py
│   ├── p300_menu.py
│   ├── p300_composer.py
│   └── web/index.html
└── weights/              ← calibration outputs
    ├── riemann_mi_*.pkl
    ├── p300_lda.pkl
    ├── asr_state.pkl
    └── state.json
```

---

## TL;DR for the AI assistant

1. The participant's app lives in `examples/` (or wherever they want) and
   uses `from bci_client import BCIClient`.
2. Three event callbacks cover 95% of use cases: `on_mi_class`,
   `on_ssvep_select`, `on_p300_select`.
3. The backend (everything in `modules/`, `api/`, `pipeline.py`,
   `server.py`, `app_state.py`) is off-limits unless the participant
   really asks.
4. Calibration is done through the dashboard at `http://localhost:5173`
   BEFORE running the app.
5. The simulator (`./start.sh` without `--real`) produces noise — useful
   for plumbing tests, not for evaluating accuracy.
6. Fork the closest example; modify in place; don't start from scratch.
7. **Settings are global**: dashboard changes propagate to the app within
   ~1 second. There is one backend state, shared by every WS client.
8. **For SSVEP**, you MUST render flickering targets at one or more of
   `7.5, 8.57, 12.0, 20.0 Hz`. Use time-based square-wave flicker
   (`((time_seconds * freq) % 1) < 0.5`), never frame-counted.
