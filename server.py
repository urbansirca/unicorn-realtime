"""FastAPI + WebSocket backend for the realtime EEG frontend.

Architecture:
  - A background thread holds the LSL inlet and the ring buffer, and at a fixed
    cadence runs MI prediction, bandpower, cognitive metrics, and SSVEP CCA.
  - Results land in a lock-guarded `state` dict.
  - The /ws endpoint snapshots and broadcasts `state` to clients at WS_FPS Hz.

Extend by: adding a new field to `state`, computing it in `pipeline_worker`, and
reading it from a new React component. The payload shape is the only contract.
"""

import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pylsl import StreamInlet, resolve_byprop

from config import ELECTRODES
from modules.bandpower import bandpowers, cognitive_metrics
from modules.cleaner import SubspaceCleaner, clean_window
from modules.ku_mi_neurorvq import PRESETS, load_model, predict
from modules.preprocess import FS, N_EEG, preprocess
from modules.ssvep import SSVEPClassifier

# ---------- config ----------
BUFFER_SEC = 5
WINDOW_SEC = 4
WIN_SAMPLES = WINDOW_SEC * FS
INFER_STRIDE_S = 1.0
WS_FPS = 10
SSVEP_FREQS = [7.5, 8.57, 12.0, 15.0]
MI_PRESET = "ku_mi"  # initial preset; switchable at runtime via POST /mi/preset

# Holds the currently loaded MI model. The worker thread reads `model_holder["model"]`
# each inference; the HTTP endpoint can swap it under `model_swap_lock`. Python
# attribute assignment is atomic, so the worker never sees a torn state.
model_holder: dict[str, Any] = {"model": None, "preset": MI_PRESET}
model_swap_lock = threading.Lock()

# Output-side stabilization. `smooth=True` enables EMA on the probability vector
# AND a margin gate (top class must beat second by `gate_margin`, else "—").
# The two are coupled because gating raw, flickery probs just flickers the label.
mi_settings: dict[str, Any] = {"smooth": False, "ema_alpha": 0.35, "gate_margin": 0.15}

# Cued MI calibration protocol for the Riemannian classifier.
MI_CAL_CUE_DUR = 2.0       # instruction shown, user prepares
MI_CAL_RECORD_DUR = float(WINDOW_SEC)  # imagery; window must equal WIN_SAMPLES
MI_CAL_REST_DUR = 2.0      # relax between trials
RIEMANN_WEIGHTS = "weights/riemann_mi.pkl"
RIEMANN_CLASSES = PRESETS["riemann"]["classes"]  # ["none", "left", "right"]

# ---------- shared state ----------
state: dict[str, Any] = {
    "eeg_new": [],           # list[list[float]] – new RAW EEG samples since last WS frame (channels 0-7)
    "eeg_clean_new": [],     # list[list[float]] – cleaned (HP+IMU+subspace) samples appended per inference tick
    "bandpower": None,       # {band: [per-channel power]}
    "cognitive": None,       # {metric: value}
    "mi": None,              # {class, probs}
    "ssvep": None,           # {freqs, corrs, predicted_freq}
    "status": {
        "battery": None,
        "samples_seen": 0,
        "connected": False,
        "stream_name": None,
    },
    "calibration": {
        "active": False,
        "remaining_s": 0.0,
        "duration_s": 0.0,
        "_samples": [],          # internal — cognitive samples for baseline z-scoring
        "_eeg_chunks": [],       # internal — post-IMU EEG for subspace cleaner fit
        "_started_at": None,
    },
    "baseline": None,            # {mean: {metric: val}, std: {metric: val}}
    "asr_fitted": False,         # set True after the subspace cleaner is calibrated
    "ssvep_window_s": 4.0,       # SSVEP CCA window length (1.0–WINDOW_SEC seconds)
    "mi_cal": {                  # cued MI calibration protocol state
        "active": False,
        "phase": "idle",         # idle | cue | record | rest | fitting | done | error
        "phase_remaining_s": 0.0,
        "trial_idx": 0,
        "total_trials": 0,
        "current_label": None,
        "trials_per_class": 0,
        "classes": list(RIEMANN_CLASSES),
        "fitted": os.path.exists(RIEMANN_WEIGHTS),
        "fit_accuracy": None,
        "error": None,
        "_seq": [],              # internal — int labels for each trial
        "_trials_X": [],         # internal — captured cleaned windows
        "_trials_y": [],         # internal — labels (parallel to _trials_X)
        "_phase_start": None,
        "_phase_dur": 0.0,
        "_fit_started": False,
    },
}
lock = threading.Lock()
stop_event = threading.Event()

# Subspace artifact cleaner (ASR-style). IMU regression is stateless and called
# directly inside `clean_window` each tick; only the subspace cleaner is fitted.
subspace_cleaner = SubspaceCleaner(sfreq=FS, cutoff=3.0)


class CalibrateReq(BaseModel):
    duration_s: float = 30.0


class PresetReq(BaseModel):
    preset: str


class MISettingsReq(BaseModel):
    smooth: bool


class SSVEPWindowReq(BaseModel):
    window_s: float


class MICalStartReq(BaseModel):
    trials_per_class: int = 20


def pipeline_worker() -> None:
    """Pull from LSL, fill ring buffer, run all predictors on a stride."""
    print("[pipeline] resolving LSL stream...")
    streams = resolve_byprop("type", "EEG", timeout=10)
    if not streams:
        print("[pipeline] no EEG stream found")
        return
    inlet = StreamInlet(streams[0])
    info = inlet.info()
    n_ch = info.channel_count()
    print(f"[pipeline] connected: {info.name()} @ {info.nominal_srate()} Hz")

    with lock:
        state["status"]["connected"] = True
        state["status"]["stream_name"] = info.name()

    buffer = np.zeros((BUFFER_SEC * FS, n_ch), dtype=np.float32)
    samples_seen = 0
    since_last_infer = 0
    infer_samples = int(INFER_STRIDE_S * FS)

    print("[pipeline] loading NeuroRVQ...")
    with model_swap_lock:
        if model_holder["model"] is None:
            model_holder["model"] = load_model(model_holder["preset"])
    ssvep_clf = SSVEPClassifier(SSVEP_FREQS, FS, channels=[4, 5, 6, 7])
    print("[pipeline] running")

    # EMA state for MI smoothing. Reset on preset switch (class count may change).
    ema_probs: np.ndarray | None = None
    last_preset: str | None = None

    while not stop_event.is_set():
        chunk, _ = inlet.pull_chunk(timeout=0.1, max_samples=250)
        if not chunk:
            continue
        arr = np.asarray(chunk, dtype=np.float32)
        n = len(arr)
        buffer[:-n] = buffer[n:]
        buffer[-n:] = arr
        samples_seen += n
        since_last_infer += n

        with lock:
            # ship only EEG channels to the frontend (8 cols, not 16)
            state["eeg_new"].extend(arr[:, :N_EEG].tolist())
            state["status"]["samples_seen"] = samples_seen
            state["status"]["battery"] = float(arr[-1, 14])

        # Stream cleaned EEG paired with each raw chunk so the EEG tab can
        # overlay/scroll smoothly. Cleaning the full window each chunk costs a
        # few ms — fine at ~10 Hz. We ship only the trailing `n` samples so the
        # cadence (and per-tick sample count) matches the raw stream exactly.
        eeg_clean_cache: np.ndarray | None = None
        window_for_infer: np.ndarray | None = None
        if samples_seen >= WIN_SAMPLES:
            window_for_infer = buffer[-WIN_SAMPLES:]
            eeg_clean_cache = clean_window(
                window_for_infer[:, :N_EEG].T,
                window_for_infer[:, 8:14].T,
                subspace_cleaner,
                fs=FS,
            )
            with lock:
                state["eeg_clean_new"].extend(eeg_clean_cache[:, -n:].T.tolist())

        # ---- MI calibration tick (runs every LSL pull, not just every infer) ----
        do_fit = False
        fit_payload: tuple[np.ndarray, np.ndarray, list[str]] | None = None
        if samples_seen >= WIN_SAMPLES:
            with lock:
                cal_mi = state["mi_cal"]
                if cal_mi["active"]:
                    now = time.time()
                    rem = cal_mi["_phase_dur"] - (now - cal_mi["_phase_start"])
                    cal_mi["phase_remaining_s"] = max(0.0, rem)
                    if rem <= 0.0:
                        phase = cal_mi["phase"]
                        if phase == "cue":
                            cal_mi["phase"] = "record"
                            cal_mi["_phase_start"] = now
                            cal_mi["_phase_dur"] = MI_CAL_RECORD_DUR
                        elif phase == "record":
                            # End of record: capture the last WIN_SAMPLES of cleaned EEG.
                            win = buffer[-WIN_SAMPLES:]
                            eeg_clean_t = clean_window(
                                win[:, :N_EEG].T, win[:, 8:14].T, subspace_cleaner, fs=FS
                            )
                            cal_mi["_trials_X"].append(eeg_clean_t.copy())
                            cal_mi["_trials_y"].append(int(cal_mi["_seq"][cal_mi["trial_idx"]]))
                            cal_mi["phase"] = "rest"
                            cal_mi["_phase_start"] = now
                            cal_mi["_phase_dur"] = MI_CAL_REST_DUR
                        elif phase == "rest":
                            cal_mi["trial_idx"] += 1
                            if cal_mi["trial_idx"] >= cal_mi["total_trials"]:
                                cal_mi["phase"] = "fitting"
                                cal_mi["_phase_dur"] = 0.0
                                cal_mi["phase_remaining_s"] = 0.0
                                if not cal_mi["_fit_started"]:
                                    cal_mi["_fit_started"] = True
                                    do_fit = True
                                    fit_payload = (
                                        np.stack(cal_mi["_trials_X"]),
                                        np.asarray(cal_mi["_trials_y"], dtype=np.int64),
                                        list(cal_mi["classes"]),
                                    )
                            else:
                                cal_mi["phase"] = "cue"
                                cal_mi["_phase_start"] = now
                                cal_mi["_phase_dur"] = MI_CAL_CUE_DUR
                                cal_mi["current_label"] = cal_mi["classes"][
                                    cal_mi["_seq"][cal_mi["trial_idx"]]
                                ]

        if do_fit and fit_payload is not None:
            X_fit, y_fit, classes_fit = fit_payload
            try:
                from modules.riemann_mi import RiemannMI
                rmi = RiemannMI()
                score = rmi.fit(X_fit, y_fit, classes_fit, fs=FS)
                os.makedirs(os.path.dirname(RIEMANN_WEIGHTS), exist_ok=True)
                rmi.save(RIEMANN_WEIGHTS)
                with lock:
                    state["mi_cal"]["phase"] = "done"
                    state["mi_cal"]["active"] = False
                    state["mi_cal"]["fit_accuracy"] = score
                    state["mi_cal"]["fitted"] = True
                    state["mi_cal"]["_trials_X"] = []
                    state["mi_cal"]["_trials_y"] = []
                print(f"[mi-cal] fitted RiemannMI, CV acc={score:.3f}, saved to {RIEMANN_WEIGHTS}")
            except Exception as e:
                with lock:
                    state["mi_cal"]["phase"] = "error"
                    state["mi_cal"]["active"] = False
                    state["mi_cal"]["error"] = str(e)
                print(f"[mi-cal] fit failed: {e}")

        if samples_seen < WIN_SAMPLES or since_last_infer < infer_samples:
            continue
        since_last_infer = 0

        window = window_for_infer if window_for_infer is not None else buffer[-WIN_SAMPLES:]
        eeg_raw = window[:, :N_EEG].T          # (8, 1000) at 250 Hz

        try:
            # Reuse the streaming-cache cleaned window if available; otherwise
            # compute on demand (only happens on the very first inference tick
            # where the buffer just became full).
            if eeg_clean_cache is not None:
                eeg_clean = eeg_clean_cache
            else:
                imu_raw = window[:, 8:14].T
                eeg_clean = clean_window(eeg_raw, imu_raw, subspace_cleaner, fs=FS)

            bp = bandpowers(eeg_clean, FS)
            cog = cognitive_metrics(eeg_clean, FS)
            # SSVEP can use a configurable shorter sub-window for faster response.
            with lock:
                ssvep_win_s = state["ssvep_window_s"]
            ssvep_n = max(int(FS), min(int(ssvep_win_s * FS), WIN_SAMPLES))
            ssvep_freq, ssvep_corrs = ssvep_clf.predict(eeg_clean[:, -ssvep_n:])

            # MI inference: Riemannian classifier consumes cleaned 250 Hz EEG directly;
            # NeuroRVQ presets need the additional notch/bandpass/downsample to 200 Hz.
            model = model_holder["model"]
            kind = PRESETS[model_holder["preset"]].get("kind", "neurorvq")
            if kind == "riemann":
                mi_class, mi_probs = model.predict(eeg_clean)
            else:
                window_clean = window.copy()
                window_clean[:, :N_EEG] = eeg_clean.T
                x = preprocess(window_clean)
                mi_class, mi_probs = predict(model, x)
            mi_probs = np.asarray(mi_probs)
        except Exception as e:
            print(f"[pipeline] inference error: {e}")
            continue

        with lock:
            state["bandpower"] = {k: v.tolist() for k, v in bp.items()}
            state["cognitive"] = cog
            state["ssvep"] = {
                "freqs": SSVEP_FREQS,
                "corrs": ssvep_corrs.tolist(),
                "predicted_freq": ssvep_freq,
            }
            cur_preset = model_holder["preset"]
            if cur_preset != last_preset:
                ema_probs = None
                last_preset = cur_preset

            if mi_settings["smooth"]:
                alpha = float(mi_settings["ema_alpha"])
                if ema_probs is None or ema_probs.shape != mi_probs.shape:
                    ema_probs = mi_probs.copy()
                else:
                    ema_probs = alpha * mi_probs + (1.0 - alpha) * ema_probs
                display = ema_probs
            else:
                # Drop EMA history so re-enabling smoothing starts fresh.
                ema_probs = None
                display = mi_probs

            top_idx = int(display.argmax())
            if len(display) >= 2:
                top_two = np.partition(display, -2)[-2:]
                margin = float(top_two.max() - top_two.min())
            else:
                margin = 1.0
            gated = bool(mi_settings["smooth"] and margin < float(mi_settings["gate_margin"]))
            label = "—" if gated else model.classes[top_idx]

            state["mi"] = {
                "class": label,
                "probs": display.tolist(),
                "preset": cur_preset,
                "classes": list(model.classes),
                "gated": gated,
            }

            # (eeg_clean_new is now shipped per-chunk above to keep it
            # sample-aligned with the raw stream.)

            # Calibration: collect cognitive samples (for z-score baseline) and
            # the new EEG chunk (for subspace cleaner fit). Finalize both at end.
            cal = state["calibration"]
            if cal["active"]:
                cal["_samples"].append(cog)
                # Only the most-recent stride of cleaned EEG is "new" — avoid
                # duplicating the overlap from the sliding window.
                cal["_eeg_chunks"].append(eeg_clean[:, -infer_samples:].copy())
                elapsed = time.time() - cal["_started_at"]
                cal["remaining_s"] = max(0.0, cal["duration_s"] - elapsed)
                if elapsed >= cal["duration_s"]:
                    if cal["_samples"]:
                        keys = list(cog.keys())
                        arr = {k: np.array([s[k] for s in cal["_samples"]]) for k in keys}
                        state["baseline"] = {
                            "mean": {k: float(v.mean()) for k, v in arr.items()},
                            "std": {k: float(v.std() + 1e-6) for k, v in arr.items()},
                        }
                        print(f"[pipeline] baseline set after {len(cal['_samples'])} samples")
                    if cal["_eeg_chunks"]:
                        big_eeg = np.concatenate(cal["_eeg_chunks"], axis=1)
                        try:
                            subspace_cleaner.fit(big_eeg.astype(np.float64))
                            state["asr_fitted"] = True
                            print(f"[pipeline] subspace cleaner fitted on {big_eeg.shape[1]} samples")
                        except Exception as e:
                            print(f"[pipeline] subspace fit failed: {e}")
                    cal["active"] = False
                    cal["remaining_s"] = 0.0
                    cal["_samples"] = []
                    cal["_eeg_chunks"] = []
                    cal["_started_at"] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = threading.Thread(target=pipeline_worker, daemon=True)
    t.start()
    yield
    stop_event.set()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "ok": True,
        "fs": FS,
        "n_eeg": N_EEG,
        "electrodes": ELECTRODES,
        "ssvep_freqs": SSVEP_FREQS,
        "mi_preset": model_holder["preset"],
        "mi_presets": {name: cfg["classes"] for name, cfg in PRESETS.items()},
    }


@app.post("/mi/settings")
def set_mi_settings(req: MISettingsReq):
    mi_settings["smooth"] = bool(req.smooth)
    return {"ok": True, "settings": {"smooth": mi_settings["smooth"]}}


@app.post("/mi/preset")
def set_mi_preset(req: PresetReq):
    if req.preset not in PRESETS:
        return {"ok": False, "error": f"unknown preset {req.preset!r}",
                "available": list(PRESETS)}
    with model_swap_lock:
        try:
            new_model = load_model(req.preset)
        except FileNotFoundError as e:
            return {"ok": False, "error": f"weights not found: {e}. "
                    "If preset is 'riemann', run MI Calibration first."}
        model_holder["model"] = new_model
        model_holder["preset"] = req.preset
    print(f"[pipeline] switched MI preset → {req.preset}")
    return {"ok": True, "preset": req.preset, "classes": list(new_model.classes)}


@app.post("/calibrate/start")
def calibrate_start(req: CalibrateReq):
    with lock:
        state["calibration"] = {
            "active": True,
            "remaining_s": req.duration_s,
            "duration_s": req.duration_s,
            "_samples": [],
            "_eeg_chunks": [],
            "_started_at": time.time(),
        }
    return {"ok": True, "duration_s": req.duration_s}


@app.post("/calibrate/reset")
def calibrate_reset():
    with lock:
        state["baseline"] = None
        state["asr_fitted"] = False
        state["calibration"] = {
            "active": False,
            "remaining_s": 0.0,
            "duration_s": 0.0,
            "_samples": [],
            "_eeg_chunks": [],
            "_started_at": None,
        }
    subspace_cleaner.reset()
    return {"ok": True}


@app.post("/mi/calibrate/start")
def mi_calibrate_start(req: MICalStartReq):
    trials_per_class = max(1, int(req.trials_per_class))
    with lock:
        if state["status"]["samples_seen"] < WIN_SAMPLES:
            return {"ok": False, "error": "buffer not full yet — wait a few seconds"}
        if state["mi_cal"]["active"]:
            return {"ok": False, "error": "calibration already running"}
        rng = np.random.default_rng()
        n_classes = len(RIEMANN_CLASSES)
        labels = np.repeat(np.arange(n_classes), trials_per_class)
        rng.shuffle(labels)
        state["mi_cal"] = {
            **state["mi_cal"],
            "active": True,
            "phase": "cue",
            "phase_remaining_s": MI_CAL_CUE_DUR,
            "trial_idx": 0,
            "total_trials": int(len(labels)),
            "current_label": RIEMANN_CLASSES[int(labels[0])],
            "trials_per_class": trials_per_class,
            "fit_accuracy": None,
            "error": None,
            "_seq": labels.tolist(),
            "_trials_X": [],
            "_trials_y": [],
            "_phase_start": time.time(),
            "_phase_dur": MI_CAL_CUE_DUR,
            "_fit_started": False,
        }
    print(f"[mi-cal] start: {trials_per_class}/class × {n_classes} = {len(labels)} trials")
    return {"ok": True, "total_trials": int(len(labels))}


@app.post("/mi/calibrate/stop")
def mi_calibrate_stop():
    with lock:
        cal = state["mi_cal"]
        cal["active"] = False
        cal["phase"] = "idle"
        cal["phase_remaining_s"] = 0.0
        cal["current_label"] = None
        cal["_trials_X"] = []
        cal["_trials_y"] = []
        cal["_seq"] = []
        cal["_fit_started"] = False
    return {"ok": True}


@app.post("/ssvep/window")
def set_ssvep_window(req: SSVEPWindowReq):
    # Clamp to [1.0, WINDOW_SEC]: shorter than 1s makes CCA unstable; longer than
    # WINDOW_SEC isn't available without enlarging the upstream window/buffer.
    win = max(1.0, min(float(req.window_s), float(WINDOW_SEC)))
    with lock:
        state["ssvep_window_s"] = win
    return {"ok": True, "window_s": win}


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await asyncio.sleep(1.0 / WS_FPS)
            with lock:
                cal = state["calibration"]
                baseline = state["baseline"]
                cog = state["cognitive"]
                cognitive_z = None
                if baseline and cog:
                    cognitive_z = {
                        k: (cog[k] - baseline["mean"][k]) / baseline["std"][k]
                        for k in cog
                    }
                payload = {
                    "eeg_new": state["eeg_new"],
                    "eeg_clean_new": state["eeg_clean_new"],
                    "bandpower": state["bandpower"],
                    "cognitive": cog,
                    "cognitive_z": cognitive_z,
                    "baseline": baseline,
                    "calibration": {
                        "active": cal["active"],
                        "remaining_s": cal["remaining_s"],
                        "duration_s": cal["duration_s"],
                    },
                    "asr_fitted": state["asr_fitted"],
                    "mi": state["mi"],
                    "mi_preset": model_holder["preset"],
                    "mi_presets": {name: cfg["classes"] for name, cfg in PRESETS.items()},
                    "mi_settings": {"smooth": mi_settings["smooth"]},
                    "mi_cal": {k: v for k, v in state["mi_cal"].items() if not k.startswith("_")},
                    "ssvep": state["ssvep"],
                    "ssvep_window_s": state["ssvep_window_s"],
                    "status": dict(state["status"]),
                    "electrodes": ELECTRODES,
                    "fs": FS,
                    "n_eeg": N_EEG,
                }
                state["eeg_new"] = []
                state["eeg_clean_new"] = []
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
