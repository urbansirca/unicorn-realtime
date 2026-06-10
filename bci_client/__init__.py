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

on_bandpower(bp)          — every frame, bp = {delta:[...], theta:[...], ...}
on_cognitive(cog)         — every frame, cog = {engagement, theta_beta_frontal, ...}
                            (raw values; available immediately, no calibration needed)
on_cognitive_z(cog_z)     — every frame, same keys as on_cognitive but z-scored
                            (only fires after a baseline calibration is done)

Polling-style access
--------------------
If you'd rather pull current state than register callbacks, every event
also has a property:

    bci.mi_class           # str | None
    bci.ssvep_freq         # float | None
    bci.cognitive          # dict | None  (raw)
    bci.cognitive_z        # dict | None  (z-scored; None until baseline cal is done)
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
        self._cb_bandpower: list[Callable[[dict], None]] = []
        self._cb_cognitive: list[Callable[[dict], None]] = []
        self._cb_cognitive_z: list[Callable[[dict], None]] = []

        # Last-state for edge detection
        self._last_mi_class: str | None = None
        self._last_ssvep_freq: float | None = None

        # Most-recent values (for polling-style access)
        self.latest_frame: Frame | None = None
        self.mi_class: str | None = None
        self.ssvep_freq: float | None = None
        self.cognitive: dict | None = None
        self.cognitive_z: dict | None = None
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

    def on_bandpower(self, fn: Callable[[dict], None]):
        self._cb_bandpower.append(fn); return fn

    def on_cognitive(self, fn: Callable[[dict], None]):
        self._cb_cognitive.append(fn); return fn

    def on_cognitive_z(self, fn: Callable[[dict], None]):
        """Fires every frame, but only after baseline calibration is set.
        Each value is a z-score (deviations from the user's personal mean)."""
        self._cb_cognitive_z.append(fn); return fn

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

        cog_z = frame.get("cognitive_z")
        if cog_z is not None:
            self.cognitive_z = cog_z
            for cb in self._cb_cognitive_z:
                _safe_call(cb, cog_z)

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


def _safe_call(fn: Callable, *args) -> None:
    """Never let a user callback crash the WS thread."""
    try:
        fn(*args)
    except Exception as e:
        print(f"[bci] callback {fn.__name__} raised: {e}")
