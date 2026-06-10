# CLAUDE.md — building apps on this BCI platform

You are helping a hackathon participant write an app that responds to live
brain signals. The hard parts (EEG acquisition, cleaning, two classifiers,
calibration UI) are already built. **Your job is to help the participant
build a NEW APP on top — not to modify the backend.**

This file is your context. Read it before suggesting code.

---

## 0. Boundaries — read first

### You ARE building
- A new app, usually in `examples/<name>.py` or in a folder the participant
  picks (`apps/their_idea/`, etc.).
- This app subscribes to the BCI signal feed via the `bci_client` SDK and
  reacts to events (MI class changes, SSVEP frequency picks).

### You are NOT touching, unless explicitly asked

These files keep the BCI working. Breaking them mid-hackathon is a recovery
problem the participant doesn't have time to debug.

| Don't touch | Why |
|---|---|
| `server.py`, `pipeline.py`, `app_state.py` | The backend — owns LSL, buffering, classifiers, state. |
| `modules/` | Signal processing internals (cleaning, MI, SSVEP, persistence). |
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

### Connecting a real Unicorn headset — set the serial device name

`unicorn2lsl.py` reads the Unicorn's serial port path from a `.env` file
at the repo root. The variable is `SERIAL_DEVICE`. If it's missing or
wrong, `./start.sh --real` will crash with a connection error from
`pyserial` and no helpful explanation.

The simulator (`./start.sh` without `--real`) ignores this — it
generates synthetic LSL data and doesn't touch a serial port. So you
only need `.env` when running against a real device.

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
                          → MI (Riemann, continuous)              ──► Participant app
                                                                       (THIS IS WHAT YOU BUILD)
                        HTTP /calibrate /mi /ssvep                      Subscribes via
                        WebSocket /ws  (10 Hz state snapshot)            bci_client.BCIClient.
```

The dashboard and the participant's app are **independent WS clients**.
They don't interfere with each other.

### Settings are global — the dashboard and your app share one backend

**Critical:** everything in the dashboard's UI mutates the same backend
state that the participant's app reads. There is one backend, one
`AppState`, one inference loop. The dashboard is just another WS+HTTP
client. Implications:

- If the participant moves the SSVEP threshold slider on the dashboard,
  the next `on_ssvep_select` event in their app will reflect the new
  threshold within ~1 second (one inference tick).
- If they switch the active MI preset from `riemann_clean` to
  `riemann_raw` on the dashboard, their app's `on_mi_class` callback
  reflects the swap on the next inference tick.
- If they enable MI smoothing on the dashboard, their app sees fewer
  spurious class changes.
- There is no per-client configuration. Settings that the participant
  changes from inside their app code (by POSTing to `/mi/settings`,
  `/ssvep/threshold`, etc.) will also affect the dashboard's display.
- All settings persist to disk (`weights/state.json`) — see §12. So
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
| MI classifier weights | MI Calibrate tab | Loaded at worker start; can be hot-swapped via `POST /mi/preset` |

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
    # Fires when the gated MI class CHANGES. Will NOT fire while the
    # prediction is gated (low-confidence) — gated periods produce no event.
    #
    # Args:
    #   label : str           # one of the active preset's classes, e.g.
    #                         # "none" | "left" | "right" for riemann_clean
    #   probs : list[float]   # per-class probability vector, same order
    #                         # and length as the preset's classes;
    #                         # sums to ~1.0. Example: [0.12, 0.81, 0.07]
    ...

@bci.on_ssvep_select
def handle(freq: float) -> None:
    # Fires when the predicted SSVEP frequency CHANGES (and is above the
    # CCA threshold). `freq` is always one of the configured target
    # frequencies, currently:  7.5 | 8.57 | 10.0 | 12.0  (Hz)
    ...

@bci.on_frame
def handle(frame: dict) -> None:
    # Fires every WS frame (~10 Hz). `frame` is the raw WS JSON dict.
    # See §4 for the full shape. Abbreviated:
    # {
    #   "eeg_new":       list[list[float]],  # new raw samples, 8 ch each
    #   "eeg_clean_new": list[list[float]],  # same, after cleaning
    #   "mi": {
    #     "class":   str,            # current label
    #     "probs":   list[float],    # per-class probabilities
    #     "preset":  str,            # e.g. "riemann_clean"
    #     "classes": list[str],      # class names, ordering of `probs`
    #     "gated":   bool,           # true => ignore `class`
    #   } | None,
    #   "ssvep": {
    #     "freqs":          list[float],     # target Hz list
    #     "corrs":          list[float],     # CCA correlation per target
    #     "predicted_freq": float | None,    # None if below threshold
    #     "max_corr":       float,
    #   } | None,
    #   "bandpower":   {...} | None,   # see on_bandpower
    #   "cognitive":   {...} | None,   # see on_cognitive
    #   "cognitive_z": dict | None,    # z-scored cognitive (if baseline set)
    #   "electrodes":  list[str],      # ["Fz","C3","Cz","C4","Pz","PO7","Oz","PO8"]
    #   "fs": 250, "n_eeg": 8,
    #   "status": {"battery": float|None, "samples_seen": int,
    #              "connected": bool, "stream_name": str|None},
    #   "calibration": {"active": bool, "remaining_s": float, "duration_s": float},
    #   "asr_fitted": bool, "mi_cal": {...}, "baseline": {...} | None,
    #   "mi_preset": str, "mi_settings": {"smooth": bool},
    #   "ssvep_window_s": float, "ssvep_threshold": float,
    # }
    ...

@bci.on_bandpower
def handle(bp: dict) -> None:
    # Every frame. Each value is a list of 8 floats — one per electrode,
    # in the channel order given by frame["electrodes"] (Fz, C3, Cz, C4,
    # Pz, PO7, Oz, PO8). Units: µV² (power).
    # bp = {
    #   "delta": [f0, f1, f2, f3, f4, f5, f6, f7],   # 0.5–4 Hz
    #   "theta": [...],                              # 4–8 Hz
    #   "alpha": [...],                              # 8–13 Hz
    #   "beta":  [...],                              # 13–30 Hz
    #   "gamma": [...],                              # 30–45 Hz
    # }
    ...

@bci.on_cognitive
def handle(cog: dict) -> None:
    # Every frame. Raw (not z-scored) cognitive metrics; all floats.
    # Available from boot — no calibration required. For z-scores, use
    # on_cognitive_z below.
    # cog = {
    #   "engagement":         float,  # beta / (alpha + theta), Pope index
    #   "theta_beta_frontal": float,  # frontal theta / beta ratio
    #   "cognitive_load":     float,  # frontal theta / parietal alpha
    #   "posterior_alpha":    float,  # mean alpha over Oz/PO7/PO8
    # }
    ...

@bci.on_cognitive_z
def handle(cog_z: dict) -> None:
    # Every frame, but ONLY after a baseline calibration has been run
    # from the dashboard's Calibrate tab. Same keys as on_cognitive,
    # but values are z-scores: deviations from the user's personal
    # mean in units of their own std. 0 ≈ resting state, +1 ≈ one std
    # above their baseline, etc. Use this when you want a
    # user-comparable signal (e.g. "is engagement up vs. their normal?").
    # cog_z = {
    #   "engagement":         float,  # z-scored
    #   "theta_beta_frontal": float,
    #   "cognitive_load":     float,
    #   "posterior_alpha":    float,
    # }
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
bci.cognitive      # dict | None  — latest raw cognitive metrics
bci.cognitive_z    # dict | None  — latest z-scored cognitive metrics
                   #                (None until baseline calibration is run)
bci.bandpower      # dict | None  — latest bandpower per channel
```

Reading these is non-blocking and thread-safe. Useful in pygame's render
loop where you just want "what's the current state right now."

### Threading model — IMPORTANT

Callbacks run in the SDK's WebSocket thread, NOT the main thread. For:
- **pygame**: have the callback write to a shared dict; have the render
  loop read from it. (See `examples/mi_breakout.py`.)
- **tkinter**: marshal back to the main thread with `root.after(0, lambda: ...)`.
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
participant's app rarely needs them. Settings can be POSTed from an app
if you really need to, but normally the dashboard is the place to tune.

### Settings (rarely changed from an app — the dashboard handles this)

- `POST /mi/settings`         `{smooth: bool}`
- `POST /mi/preset`           `{preset: "riemann_clean" | "riemann_raw"}`
- `POST /ssvep/window`        `{window_s: 1.0..4.0}`
- `POST /ssvep/threshold`     `{threshold: 0.0..1.0}`

**Remember (see §2): these settings are GLOBAL.** Posting to any of
these endpoints changes the backend state seen by every WS client,
including the dashboard. If the participant's app POSTs a new SSVEP
threshold, the dashboard's threshold slider will jump too. Treat the
dashboard as the canonical place to tweak settings; only POST from your
app if there's a specific reason to override.

Settings persist to disk (see §12) — calibrating once is enough.

---

## 6. Which modality to pick

This is the first design decision. It depends on the app's interaction
shape. Read the next subsection first — the signal-class distinction
drives most of the picker.

### Two kinds of brain signals — exogenous vs endogenous

EEG paradigms split into two fundamental categories. Understanding the
difference is the fastest way to know which modality fits your app.

**Exogenous signals** are the brain's *response* to an external
stimulus. The user looks at, hears, or feels something, and their
brain produces a measurable reaction. The signal exists only while
the stimulus is on. SSVEP is exogenous: the user looks at a flicker,
visual cortex synchronizes to its frequency.

**Endogenous signals** are *self-generated* by the user — no external
trigger. The brain produces them on the user's intent (or just from
ongoing brain state). Motor imagery and cognitive metrics are both
endogenous; the difference between them is *active* vs *passive*.

- **Active endogenous**: the user deliberately produces the signal
  (imagining left/right hand movement for MI). Requires conscious
  effort each time.
- **Passive endogenous**: the signal arises from background brain
  state (engagement, alpha rhythm). The user does nothing specific;
  the system reads what's already there.

**A map of when to use which:**

| Modality | Signal class | Stimulus on screen? | Calibration | User effort | Output type | Latency | Good for |
|---|---|---|---|---|---|---|---|
| **SSVEP** | Exogenous | Required — flickering targets | None | Low (just look) | Discrete pick (1 of N) | ~1 s | Menus, smart-home, directional control, picking from a fixed set |
| **MI** | Endogenous active | None | ~3 min/session | High (mental imagery) | Continuous class | ~1 s | Continuous control (cursor, paddle), binary decisions, hands-free games |
| **Cognitive metrics** | Endogenous passive | None | 30 s baseline | Zero (just exist) | Continuous floats | Real-time | Adaptive difficulty, ambient feedback, "how engaged is the user" UX |

**Design heuristics:**

- If the user needs to **pick from a set**, use **SSVEP**. Fastest,
  most reliable, no calibration. Cost: you must render flickering
  targets, which can feel intrusive for some app types.
- If the user needs **continuous control** without a stimulus on
  screen (e.g., a game world they're watching), use **MI**. Cost:
  3-minute calibration per session, accuracy is 60-80% even when
  fitted well.
- If brain state should **modify the app** (not control it), use
  **cognitive metrics**. The game gets harder when engagement is
  high, music slows when the user is tired, lights dim when they're
  drowsy. Not suitable for explicit commands.
- **You can combine them.** E.g., MI to steer, SSVEP to pick
  weapons; or cognitive metrics to modulate any SSVEP/MI app's UI.
  Just be aware: every additional paradigm adds calibration burden
  and cognitive load on the user.

The per-modality detail below assumes you've picked one of these
three buckets.

### SSVEP — "user picks one of N continuously, no calibration"
- **Output**: continuous; user's focused frequency, or null (no clear pick).
- **Calibration**: none. CCA works zero-shot.
- **Latency**: ~1 second (CCA window).
- **Good for**: directional control (4 directions), menu navigation,
  smart-home remote, anything with N discrete commands.
- **Constraint**: user must look at flickering targets. The targets must
  render at the dashboard's configured frequencies (default 7.5, 8.57,
  10.0, 12.0 Hz). The app can render these targets itself (see
  `examples/ssvep_snake.py`).
- **Edge case**: prolonged staring tires the user. Don't design apps
  requiring continuous focus for >30s.
- **Rendering the stimuli**: see §7 for a complete frontend integration
  guide (React + vanilla JS), including layout patterns and selection
  feedback.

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

### Cognitive metrics — "use brain state as a modifier, not a control"
- **Output**: every frame, dict of `engagement`, `theta_beta_frontal`,
  `cognitive_load`, `posterior_alpha`.
- **Calibration**: a 30s baseline run (dashboard "Calibrate" tab) lets the
  backend produce z-scored values.
- **Good for**: secondary signals — a game that gets harder when engagement
  drops, music that slows when the user is tired, etc. NOT for control;
  these metrics are slow and noisy.

---

## 7. SSVEP frontend integration guide

If you're building a web frontend (React, vanilla JS, or anything in a
browser) where the user controls things by looking at flickering
targets, this section walks you through the complete integration —
from rendering the stimuli to wiring selections into actions.

If you're building a pygame app instead, the same principles apply
but the code shape is different — see
[`examples/ssvep_snake.py`](examples/ssvep_snake.py) for a complete
pygame template.

### The three pieces

A SSVEP frontend needs three things:

1. **Flickering targets** rendered at one or more of the backend's
   pre-configured frequencies.
2. **A WebSocket subscription** that reads
   `frame.ssvep.predicted_freq` from `ws://localhost:8000/ws`.
3. **An action mapper** that routes each detected frequency to
   something happening in your app.

Everything else (selection feedback, layout, dwell-time confirmation)
is UX polish on top.

### Step 1 — render flickering targets

**The contract: render at one or more of these four frequencies.**

```
7.5 Hz    8.57 Hz    10.0 Hz    12.0 Hz
```

These frequencies are baked into the backend's CCA classifier at
startup (see `config.py` → `SSVEPConfig.freqs`). They are NOT mutable
at runtime via the HTTP API — to change them you'd have to edit
`config.py` and restart the backend. For a hackathon, treat them as
constants.

You don't need to use all four. Render 1–4 targets; the user can only
attend to those you render. The CCA always scores all four against
the EEG, but unrendered ones will have near-zero correlation and
naturally drop out of the prediction.

**Use time-based square-wave flicker, not frame counting.** Browsers
drop frames; refresh rates jitter. If you toggle every Nth frame, the
real flicker frequency drifts from the target and the CCA stops
matching. Drive it from the wall clock instead:

```
phase = (current_time_seconds * target_freq_hz) % 1
on    = phase < 0.5    // ON for first half of cycle, OFF for second
```

This guarantees the actual flicker frequency stays exactly at the
target Hz, regardless of frame-rate.

**React: a reusable `<SSVEPTarget>` component**

```tsx
import { useEffect, useRef } from "react";

export function SSVEPTarget({
  freq,
  label,
  selected = false,
}: {
  freq: number;
  label?: string;
  selected?: boolean;
}) {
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

  return (
    <div
      style={{
        position: "relative",
        width: 120,
        height: 120,
        background: "#fafbff",
        borderRadius: 8,
        border: selected ? "4px solid #6bd394" : "4px solid transparent",
        transition: "border-color 0.1s",
      }}
    >
      <div ref={ref} style={{ width: "100%", height: "100%" }} />
      {label && (
        <div style={{
          position: "absolute", bottom: 6, left: 0, right: 0,
          textAlign: "center", color: "#14161e", fontWeight: 600,
          pointerEvents: "none",
        }}>{label}</div>
      )}
    </div>
  );
}
```

The dashboard's `frontend/src/components/SSVEPPanel.tsx` uses this
exact pattern — you can crib from it directly.

**Vanilla HTML/JS — no React**

```html
<style>
  .ssvep-target {
    width: 120px; height: 120px;
    background: #fafbff;
    border-radius: 8px;
  }
</style>

<div class="ssvep-target" data-freq="7.5"></div>
<div class="ssvep-target" data-freq="8.57"></div>
<div class="ssvep-target" data-freq="10.0"></div>
<div class="ssvep-target" data-freq="12.0"></div>

<script>
  const targets = document.querySelectorAll(".ssvep-target");
  function tick() {
    const t = performance.now() / 1000;
    for (const el of targets) {
      const freq = parseFloat(el.dataset.freq);
      el.style.opacity = ((t * freq) % 1) < 0.5 ? "1" : "0";
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
</script>
```

### Step 2 — subscribe to the WebSocket

The backend emits a state snapshot at ~10 Hz over `/ws`. For SSVEP
the field you care about is `frame.ssvep.predicted_freq` — a `number`
when the CCA confidence is above the threshold, `null` otherwise.

**React `useBCI` hook with auto-reconnect**

```tsx
import { useEffect, useState } from "react";

export type Frame = any;  // see §4 for the full type

export function useBCI(url = "ws://localhost:8000/ws") {
  const [frame, setFrame] = useState<Frame | null>(null);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      ws = new WebSocket(url);
      ws.onopen = () => setConnected(true);
      ws.onmessage = (e) => setFrame(JSON.parse(e.data));
      ws.onclose = () => {
        setConnected(false);
        retryTimer = setTimeout(connect, 2000);
      };
    };
    connect();

    return () => {
      if (retryTimer) clearTimeout(retryTimer);
      ws?.close();
    };
  }, [url]);

  return { frame, connected };
}
```

The hook returns the latest WS frame and a connection-state boolean.
The 2-second reconnect loop keeps the app self-healing across backend
restarts.

### Step 3 — wire selections into actions

The "user picked a target" event is `predicted_freq` *changing*. Use
a `useRef` to track the previous value and trigger only on edge — so
you fire once per attention shift, not once per WS frame:

```tsx
import { useEffect, useRef } from "react";

const ACTIONS: Record<number, () => void> = {
  7.5:  () => console.log("desk lamp toggled"),
  8.57: () => console.log("audio muted"),
  10.0: () => console.log("music play/pause"),
  12.0: () => console.log("inbox opened"),
};

export function useSSVEPSelection(frame: Frame | null) {
  const lastFreqRef = useRef<number | null>(null);
  useEffect(() => {
    const freq = frame?.ssvep?.predicted_freq ?? null;
    if (freq !== lastFreqRef.current) {
      lastFreqRef.current = freq;
      if (freq !== null) {
        const match = Object.entries(ACTIONS).find(
          ([k]) => Math.abs(parseFloat(k) - freq) < 0.1
        );
        match?.[1]();
      }
    }
  }, [frame]);
}
```

The `0.1 Hz` tolerance handles floating-point round-trip through JSON
without false negatives.

### Putting it together — full smart-home remote

A complete ~70-line React app:

```tsx
import { useEffect, useRef } from "react";
import { useBCI, Frame } from "./useBCI";
import { SSVEPTarget } from "./SSVEPTarget";

const TARGETS = [
  { freq: 7.5,  label: "Lamp",  action: () => console.log("toggle lamp") },
  { freq: 8.57, label: "Mute",  action: () => console.log("mute audio") },
  { freq: 10.0, label: "Music", action: () => console.log("play/pause") },
  { freq: 12.0, label: "Inbox", action: () => console.log("open inbox") },
];

export function SmartHomeRemote() {
  const { frame, connected } = useBCI();
  const lastFreqRef = useRef<number | null>(null);

  // Edge-triggered action dispatch.
  useEffect(() => {
    const freq = frame?.ssvep?.predicted_freq ?? null;
    if (freq !== lastFreqRef.current) {
      lastFreqRef.current = freq;
      if (freq !== null) {
        TARGETS.find((t) => Math.abs(t.freq - freq) < 0.1)?.action();
      }
    }
  }, [frame]);

  const selectedFreq = frame?.ssvep?.predicted_freq ?? null;

  return (
    <div style={{
      display: "grid",
      gridTemplateColumns: "1fr 1fr",
      gap: 24,
      padding: 24,
      background: "#14161e",
      minHeight: "100vh",
      justifyItems: "center",
      alignItems: "center",
    }}>
      <h1 style={{ gridColumn: "1 / -1", color: "#d8dae5" }}>
        Smart Home {connected ? "•" : "(disconnected)"}
      </h1>
      {TARGETS.map((t) => (
        <SSVEPTarget
          key={t.freq}
          freq={t.freq}
          label={t.label}
          selected={selectedFreq != null && Math.abs(selectedFreq - t.freq) < 0.1}
        />
      ))}
    </div>
  );
}
```

Drop this into a Vite app, run alongside `./start.sh`, look at one of
the targets, and the matching action fires. The selected target gets
a green border thanks to the `selected` prop on `SSVEPTarget`.

### Layout patterns

- **Four corners** (smart-home remote, directional control): one
  target in each corner of the screen, center kept empty for status
  or game world. Used by `examples/ssvep_snake.py`.
- **2×2 grid** (button board): the smart-home remote above. Easier
  to scan than corners; works well for >4 actions arranged in pages.
- **Single target** (yes/no gate): one large target; user attends,
  action fires, target disappears for N seconds. Useful for
  confirmation prompts.
- **Inline with content**: smaller flickering targets next to clickable
  list items. Each item gets a different frequency; user picks by
  looking. Works for up to 4 list items at a time.

### Selection feedback — biofeedback that helps the user learn

The frame also carries `frame.ssvep.corrs` (per-target CCA correlation,
length matches `frame.ssvep.freqs`) and `frame.ssvep.max_corr`. Show
these to give the user real-time feedback — they learn faster when
they can see the classifier struggling vs. confidently picking their
target.

```tsx
// Confidence bar overlaid on each target.
function TargetWithConfidence({ freq, frame }: { freq: number; frame: Frame }) {
  const freqs = frame?.ssvep?.freqs ?? [];
  const corrs = frame?.ssvep?.corrs ?? [];
  const idx = freqs.findIndex((f: number) => Math.abs(f - freq) < 0.1);
  const corr = idx >= 0 ? corrs[idx] : 0;
  return (
    <div style={{ position: "relative" }}>
      <SSVEPTarget freq={freq} />
      <div style={{
        position: "absolute", bottom: -10, left: 0,
        height: 4, width: `${Math.min(100, corr * 200)}%`,
        background: "#6bd394", borderRadius: 2,
      }} />
    </div>
  );
}
```

The CCA correlation rarely exceeds 0.5 even at peak attention, so
the bar above scales `corr * 200%` to make differences visible.

### Optional: dwell-time confirmation

Default behaviour fires on any frequency change. For "click" semantics
— require the user to *commit* to a target before triggering — gate
the action on sustained attention:

```tsx
import { useEffect, useRef, useState } from "react";

export function useSSVEPDwell(frame: Frame | null, dwellMs = 1500) {
  const [committed, setCommitted] = useState<number | null>(null);
  const startRef = useRef<{ freq: number; t0: number } | null>(null);

  useEffect(() => {
    const freq = frame?.ssvep?.predicted_freq ?? null;
    if (freq == null) {
      startRef.current = null;
      return;
    }
    if (startRef.current?.freq !== freq) {
      startRef.current = { freq, t0: performance.now() };
    } else if (performance.now() - startRef.current.t0 >= dwellMs) {
      if (committed !== freq) setCommitted(freq);
    }
  }, [frame, dwellMs, committed]);

  return committed;
}
```

`committed` only changes after the user has held focus on the same
target for `dwellMs`. Drive the action off `committed` instead of
`predicted_freq` and you get a reliable click-equivalent.

### Browser gotchas

- **Background tabs throttle `requestAnimationFrame`.** A user
  switching to another tab will pause the flicker. There's no way
  to defeat this from JS — make sure your app stays in the foreground.
- **Mobile browsers throttle RAF aggressively** when the device is in
  low-power mode. Test on the actual phone before assuming it works.
- **Refresh rate.** At 60, 75, and 144 Hz, all four frequencies
  render cleanly with time-based phase. Non-standard rates can
  introduce visible jitter — record the screen at 240 FPS and inspect
  if you're seeing weird CCA performance.
- **CORS.** The dashboard's backend allows localhost only. If you
  serve the frontend from a different host/port, also add it to
  `server.py`'s `CORSMiddleware` allowlist.
- **`opacity` and `background-color` are cheap to animate; other CSS
  properties aren't.** Changing border / position / size triggers
  layout reflow and slows the flicker.

---

## 8. How to write a new app — three templates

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

# (similar for on_ssvep_select)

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

## 9. Working examples to fork

Two examples per modality. The *minimal* one is the smallest possible
demonstration. The *full app* is something to actually fork.

| File | Modality | Style | Complexity |
|---|---|---|---|
| `examples/ssvep_remote.py` | SSVEP | terminal | minimal |
| `examples/ssvep_snake.py` | SSVEP | pygame | full game (self-rendered flicker) |
| `examples/mi_cursor.py` | MI | pygame | minimal |
| `examples/mi_breakout.py` | MI | pygame | full game (paddle/ball/bricks) |
| `examples/web/index.html` | all | browser | observability dashboard |

When the participant says "I want to build X", suggest forking the
closest match — modify in place rather than from scratch.

---

## 10. Calibration workflow (what the dashboard does)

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

Calibration outputs persist to disk (`weights/*.pkl`, `weights/state.json`).
After a backend restart, the most recent calibration is restored
automatically — see §12.

---

## 11. Gotchas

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

## 12. What persists across crashes

The backend saves user settings + calibration metadata + classifier
weights + ASR cleaning state to disk. After a backend restart, the
participant's calibration survives.

| State | File | Restored on startup? |
|---|---|---|
| MI classifier weights | `weights/riemann_mi_clean.pkl`, `riemann_mi_raw.pkl` | Yes |
| ASR cleaning state | `weights/asr_state.pkl` | Yes |
| User settings (MI smoothing, SSVEP threshold, etc.) | `weights/state.json` | Yes |
| Calibration metadata (CV accuracy, baseline z-scores) | `weights/state.json` | Yes |
| In-progress calibrations (mid-trial state) | — | No (just restart calibration) |

If something gets weird ("classifier behaving badly"), the participant
can reset:
- `POST /calibrate/reset` — wipes baseline + ASR.
- For MI, just re-run calibration; the new fit overwrites the old.

---

## 13. Common participant requests + how to handle them

### "Add a new command/action to the SSVEP example"
→ Edit `ACTIONS` dict at the top of `examples/ssvep_remote.py` or
`examples/ssvep_snake.py`. No backend changes.

### "Make the MI game faster/more responsive"
→ Adjust the smoothing EMA alpha higher (more reactive, more flickery)
via `POST /mi/settings`. Or disable smoothing entirely.

### "I want to use brain signals to control [external service X]"
→ The SDK callback can call any Python code, including HTTP requests
(but spawn a thread so the WS doesn't block — see §3). Avoid hardcoded
secrets; use environment variables.

### "Add a new classifier / brain signal type"
→ This is a backend change. Confirm with the participant — it's a 2-hour
task, not a quick fork. The minimum new-classifier pattern: a
`modules/foo.py` file (model + preprocess), an `api/foo.py` router for
control endpoints, a state class in `app_state.py`, and a hook in
`pipeline.py`'s worker loop.

### "Make it work over the network / from another machine"
→ Update the WS URL: `BCIClient("ws://<backend-ip>:8000/ws")`. The
backend's CORS allows localhost only by default — also open
`server.py`'s CORS middleware to the additional origin if it's a
browser client.

### "Can I use this without a headset?"
→ Yes — `./start.sh` defaults to the simulator. All plumbing works;
classifier predictions are meaningless. Useful for app development.

---

## 14. File layout reference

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
│   └── persistence.py
├── api/                  ← FastAPI routers [DON'T TOUCH]
│   ├── calibration.py
│   ├── mi.py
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
│   └── web/index.html
└── weights/              ← calibration outputs
    ├── riemann_mi_*.pkl
    ├── asr_state.pkl
    └── state.json
```

---

## TL;DR for the AI assistant

1. The participant's app lives in `examples/` (or wherever they want) and
   uses `from bci_client import BCIClient`.
2. Two event callbacks cover 95% of use cases: `on_mi_class`,
   `on_ssvep_select`.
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
   `7.5, 8.57, 10.0, 12.0 Hz`. Use time-based square-wave flicker
   (`((time_seconds * freq) % 1) < 0.5`), never frame-counted.

---

## 15. Code is the source of truth

Guidance in this file (boundaries, design heuristics, threading rules,
gotchas) is authoritative. Specific *facts* — function names, frame
fields, HTTP routes, class names, frequencies, file paths — can drift
between edits. Before quoting a concrete value from this file, check
it against the source. Authoritative sources:

| Claim | Source |
|---|---|
| SSVEP frequencies | [config.py](config.py) → `SSVEPConfig.freqs` |
| MI presets + class labels | [modules/mi.py](modules/mi.py) → `PRESETS` |
| WS frame shape | [api/stream.py](api/stream.py), [frontend/src/types.ts](frontend/src/types.ts) |
| SDK callbacks + polling attrs | [bci_client/__init__.py](bci_client/__init__.py) |
| HTTP routes + payloads | [api/](api/) routers |
| Cognitive metric formulas | [modules/bandpower.py](modules/bandpower.py) |
| Electrodes | [config.py](config.py) → `ELECTRODES` |

When code and this file disagree, code wins.
