"""MI endpoints: preset switching, output smoothing, cued MI calibration."""

import time
import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel

from config import FS, PIPELINE, MI_CAL
from app_state import state, state_lock, model_holder, model_lock
from modules.mi import PRESETS, load_model
from modules.persistence import persist

router = APIRouter()


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class PresetReq(BaseModel):
    preset: str


class MISettingsReq(BaseModel):
    smooth: bool


class MICalStartReq(BaseModel):
    trials_per_class: int = 20


# ---------------------------------------------------------------------------
# Preset + smoothing
# ---------------------------------------------------------------------------

@router.post("/mi/settings")
def set_mi_settings(req: MISettingsReq):
    with state_lock:
        state.mi.smooth = bool(req.smooth)
    persist()
    return {"ok": True, "settings": {"smooth": state.mi.smooth}}


@router.post("/mi/preset")
def set_mi_preset(req: PresetReq):
    if req.preset not in PRESETS:
        return {"ok": False, "error": f"unknown preset {req.preset!r}",
                "available": list(PRESETS)}
    with model_lock:
        try:
            new_model = load_model(req.preset)
        except FileNotFoundError as e:
            return {"ok": False, "error": f"weights not found: {e}. "
                    "If preset is 'riemann', run MI Calibration first."}
        model_holder.model = new_model
        model_holder.preset = req.preset
    with state_lock:
        state.mi.preset = req.preset
    persist()
    print(f"[pipeline] switched MI preset → {req.preset}")
    return {"ok": True, "preset": req.preset, "classes": list(new_model.classes)}


# ---------------------------------------------------------------------------
# Cued MI calibration (Riemann)
# ---------------------------------------------------------------------------

@router.post("/mi/calibrate/start")
def mi_calibrate_start(req: MICalStartReq):
    trials_per_class = max(1, int(req.trials_per_class))
    with state_lock:
        if state.status.samples_seen < PIPELINE.win_samples:
            return {"ok": False, "error": "buffer not full yet — wait a few seconds"}
        if state.mi_cal.active:
            return {"ok": False, "error": "calibration already running"}
        rng = np.random.default_rng()
        n_classes = len(state.mi_cal.classes)
        labels = np.repeat(np.arange(n_classes), trials_per_class)
        rng.shuffle(labels)

        cal = state.mi_cal
        cal.active = True
        cal.phase = "cue"
        cal.phase_remaining_s = MI_CAL.cue_dur
        cal.trial_idx = 0
        cal.total_trials = int(len(labels))
        cal.current_label = cal.classes[int(labels[0])]
        cal.trials_per_class = trials_per_class
        cal.fit_results = {"clean": None, "raw": None}
        cal.error = None
        cal.internal.seq = labels.tolist()
        cal.internal.trials_X_clean = []
        cal.internal.trials_X_raw = []
        cal.internal.trials_y = []
        cal.internal.phase_start = time.time()
        cal.internal.phase_dur = MI_CAL.cue_dur
        cal.internal.fit_started = False
    print(f"[mi-cal] start: {trials_per_class}/class × {n_classes} = {len(labels)} trials")
    return {"ok": True, "total_trials": int(len(labels))}


@router.post("/mi/calibrate/stop")
def mi_calibrate_stop():
    with state_lock:
        cal = state.mi_cal
        cal.active = False
        cal.phase = "idle"
        cal.phase_remaining_s = 0.0
        cal.current_label = None
        cal.internal.trials_X_clean = []
        cal.internal.trials_X_raw = []
        cal.internal.trials_y = []
        cal.internal.seq = []
        cal.internal.fit_started = False
    return {"ok": True}
