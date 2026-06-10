# Unicorn Realtime BCI

Real-time EEG processing platform for the [Unicorn Hybrid Black](https://www.gtec.at/product/unicorn-hybrid-black/)
headset. Streams 8-channel EEG via LSL → cleans it → runs two classifiers
(motor imagery, SSVEP) plus continuous cognitive metrics, and exposes
everything over a WebSocket so you can build apps on top.

The hard parts (acquisition, ASR cleaning, classifiers, calibration UI) are
already done. You write a small client that subscribes to the WS and reacts
to MI / SSVEP / cognitive events.

## Install

One-time setup — creates a Python venv, installs deps, runs `npm install`
in the dashboard:

```bash
./setup.sh
```

Requires Python 3.10+ and Node 18+. For real-headset use you also need the
Unicorn Suite installed and your headset paired.

## Run

The easy way — one terminal, all three services as background processes
with logs streaming to stdout:

```bash
./start.sh                # simulator (no headset)
./start.sh --real         # real Unicorn headset
./start.sh --no-frontend  # backend + LSL only
```

`Ctrl-C` cleans up every child.

### Or run the three services manually (separate terminals)

Useful when you want isolated logs per service.

**Terminal 1 — LSL source.** Pumps EEG samples into LSL.

```bash
source .venv/bin/activate
python unicorn2lsl_sim.py    # synthetic noise, no headset needed
# or
python unicorn2lsl.py        # real Unicorn headset
```

**Terminal 2 — Backend.** FastAPI server on `http://localhost:8000`
(HTTP + WebSocket). Reads from LSL, runs cleaning + classifiers, broadcasts
state at 10 Hz on `/ws`.

```bash
source .venv/bin/activate
python server.py
```

**Terminal 3 — Dashboard.** React app on `http://localhost:5173` for
calibration and live signal-quality monitoring. Leave it open in a browser
tab during development.

```bash
cd frontend
npm run dev
```

## Calibrate before running apps

Open `http://localhost:5173` and:

1. **Calibrate tab → 30s baseline.** Unlocks z-scored cognitive metrics
   and ASR cleaning. Required for `cognitive_z.*` and best MI accuracy.
2. **MI Calibrate tab.** ~3 min, 10–20 trials/class. Required for motor
   imagery classification.
3. **SSVEP.** No calibration — CCA is zero-shot.

Calibration outputs persist to `weights/` and survive restarts.

## Build your own app

Apps subscribe to the BCI feed via the Python SDK at
[bci_client/](bci_client/) or by connecting to `ws://localhost:8000/ws`
directly.

The minimum Python app is three lines:

```python
from bci_client import BCIClient
bci = BCIClient()

@bci.on_mi_class
def handle(label, probs):
    print("MI →", label)

bci.run()
```

**[CLAUDE.md](CLAUDE.md)** is the full guide — read it before writing code.
It covers:

- Which modality to pick (MI / SSVEP / cognitive metrics) for your
  interaction shape
- The event callbacks (`on_mi_class`, `on_ssvep_select`, `on_frame`,
  `on_bandpower`, `on_cognitive`) and the polling API
- Templates for terminal, pygame, and React apps
- How to render SSVEP flickering targets correctly (time-based, not
  frame-counted)
- WebSocket frame shape for browser/JS apps
- Threading gotchas and calibration drift

Working examples live in [examples/](examples/) — fork the closest match
rather than starting from scratch:

| Example | Modality | Style |
|---|---|---|
| `ssvep_remote.py` / `ssvep_snake.py` | SSVEP | terminal / pygame |
| `mi_cursor.py` / `mi_breakout.py` | Motor imagery | pygame |
| `notion-ocean-master/` | Cognitive metrics | React (WebGL ocean) |
| `web/index.html` | All | Browser observability dashboard |

## Layout

```
server.py, pipeline.py, app_state.py   Backend — don't touch
modules/                                Signal processing internals
api/                                    FastAPI routers (/ws, /calibrate, /mi, ...)
bci_client/                             Python SDK — your main entry point
frontend/                               Dashboard (React + Vite)
examples/                               Apps to fork
weights/                                Calibration outputs (persisted)
```
