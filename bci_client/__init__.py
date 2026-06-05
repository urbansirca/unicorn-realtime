"""Thin event-callback client for the realtime-EEG WebSocket feed.

The dashboard's server emits the full app state as a JSON snapshot at
~10 Hz over `ws://localhost:8000/ws`. This client subscribes, runs the
WS loop in a daemon thread, and converts those snapshots into edge-
triggered events so your app gets called only when something changes.

For a 2-hour hackathon, the goal is: clone repo, run dashboard, do
calibration, then `from bci_client import BCIClient` and ship.

Quick start
-----------
    from bci_client import BCIClient

    bci = BCIClient()                            # ws://127.0.0.1:8000/ws

    @bci.on_mi_class
    def handle(label, probs):
        print(f"MI → {label}  {probs}")

    @bci.on_ssvep_select
    def handle(freq):
        print(f"SSVEP → {freq} Hz")

    @bci.on_p300_select
    def handle(target_id):
        print(f"P300 → button {target_id + 1}")

    bci.run()                                    # blocks; Ctrl-C to quit


What each event means
---------------------
on_frame(frame)
    Fires every WS frame (~10 Hz). `frame` is the raw dict — use it if
    you want everything (bandpower, cognitive z-scores, EEG samples).

on_mi_class(label, probs)
    Continuous classifier; fires when the gated MI class CHANGES (and
    only when not gated by the margin filter). `label` is one of the
    classifier's classes (e.g. "left"/"right"/"none"); `probs` is the
    full per-class probability list.

on_ssvep_select(freq)
    Continuous classifier; fires when the predicted frequency CHANGES
    (and only when above the CCA threshold). `freq` is the Hz value
    the user is attending to.

on_p300_select(target_id)
    Discrete event; fires once when a P300 selection round completes
    (rising edge into "done" phase). `target_id` is 0..N-1.

on_bandpower(bp)          — every frame, bp = {delta:[...], theta:[...], ...}
on_cognitive(cog)         — every frame, cog = {engagement, theta_beta_frontal, ...}

Polling-style access
--------------------
If you'd rather pull current state than register callbacks, every event
also has a property:

    bci.mi_class           # str | None
    bci.ssvep_freq         # float | None
    bci.cognitive          # dict | None
    bci.bandpower          # dict | None
    bci.latest_frame       # full raw dict | None

These are always the most recent values.
"""
from __future__ import annotations

import json
import threading
from typing import Any, Callable

import websocket   # `pip install websocket-client`


Frame = dict


class BCIClient:
    """Background WS subscriber that fires callbacks on edge-triggered events.

    Threading model: the WS lives in a daemon thread. Callbacks run in
    that thread — keep them short (no blocking IO, no long compute). For
    GUI apps (pygame, tkinter), set state from the callback and read it
    from your main loop.
    """

    def __init__(self, url: str = "ws://127.0.0.1:8000/ws") -> None:
        self.url = url

        # Event subscribers
        self._cb_frame: list[Callable[[Frame], None]] = []
        self._cb_mi: list[Callable[[str, list[float]], None]] = []
        self._cb_ssvep: list[Callable[[float], None]] = []
        self._cb_p300: list[Callable[[int], None]] = []
        self._cb_bandpower: list[Callable[[dict], None]] = []
        self._cb_cognitive: list[Callable[[dict], None]] = []

        # Last-state for edge detection
        self._last_mi_class: str | None = None
        self._last_ssvep_freq: float | None = None
        self._last_p300_phase: str | None = None

        # Most-recent values (for polling-style access)
        self.latest_frame: Frame | None = None
        self.mi_class: str | None = None
        self.ssvep_freq: float | None = None
        self.cognitive: dict | None = None
        self.bandpower: dict | None = None

        self._ws: websocket.WebSocketApp | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ---- callback registration (also usable as @decorator) -----------------
    def on_frame(self, fn: Callable[[Frame], None]):
        self._cb_frame.append(fn); return fn

    def on_mi_class(self, fn: Callable[[str, list[float]], None]):
        self._cb_mi.append(fn); return fn

    def on_ssvep_select(self, fn: Callable[[float], None]):
        self._cb_ssvep.append(fn); return fn

    def on_p300_select(self, fn: Callable[[int], None]):
        self._cb_p300.append(fn); return fn

    def on_bandpower(self, fn: Callable[[dict], None]):
        self._cb_bandpower.append(fn); return fn

    def on_cognitive(self, fn: Callable[[dict], None]):
        self._cb_cognitive.append(fn); return fn

    # ---- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        """Start the WS in a background thread; returns immediately."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._ws = websocket.WebSocketApp(
            self.url,
            on_message=self._on_message,
            on_error=lambda ws, err: print(f"[bci] ws error: {err}"),
            on_close=lambda ws, code, msg: None,
        )
        self._thread = threading.Thread(target=self._ws.run_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass

    def run(self) -> None:
        """Start + block until Ctrl-C. Use start() instead if you have
        your own main loop (pygame, tkinter, etc.)."""
        self.start()
        try:
            while not self._stop.is_set():
                self._stop.wait(0.5)
        except KeyboardInterrupt:
            self.stop()

    # ---- internal ----------------------------------------------------------
    def _on_message(self, ws: Any, raw: str) -> None:
        try:
            frame: Frame = json.loads(raw)
        except Exception as e:
            print(f"[bci] frame parse error: {e}")
            return
        self.latest_frame = frame

        for cb in self._cb_frame:
            _safe_call(cb, frame)

        bp = frame.get("bandpower")
        if bp is not None:
            self.bandpower = bp
            for cb in self._cb_bandpower:
                _safe_call(cb, bp)

        cog = frame.get("cognitive")
        if cog is not None:
            self.cognitive = cog
            for cb in self._cb_cognitive:
                _safe_call(cb, cog)

        # MI: edge-trigger on (gated-class) change.
        mi = frame.get("mi")
        if mi:
            cls = None if mi.get("gated") else mi.get("class")
            self.mi_class = cls
            if cls != self._last_mi_class:
                self._last_mi_class = cls
                if cls is not None:
                    for cb in self._cb_mi:
                        _safe_call(cb, cls, mi.get("probs", []))

        # SSVEP: edge-trigger on predicted-freq change (when above threshold).
        ssvep = frame.get("ssvep")
        if ssvep:
            f = ssvep.get("predicted_freq")
            self.ssvep_freq = f
            if f != self._last_ssvep_freq:
                self._last_ssvep_freq = f
                if f is not None:
                    for cb in self._cb_ssvep:
                        _safe_call(cb, float(f))

        # P300: rising-edge into "done" phase emits one selection event.
        p300 = frame.get("p300_run")
        if p300:
            phase = p300.get("phase")
            tgt = p300.get("selected_target")
            if (phase == "done"
                and self._last_p300_phase != "done"
                and tgt is not None):
                for cb in self._cb_p300:
                    _safe_call(cb, int(tgt))
            self._last_p300_phase = phase


def _safe_call(fn: Callable, *args) -> None:
    """Never let a user callback crash the WS thread."""
    try:
        fn(*args)
    except Exception as e:
        print(f"[bci] callback {fn.__name__} raised: {e}")
