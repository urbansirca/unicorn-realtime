"""Baseline calibration endpoints.

The baseline calibration window collects cognitive metrics (for z-score
normalization) AND cleaned EEG (for fitting the ASR subspace). Both are
finalized by the pipeline worker when the duration elapses — these endpoints
only flip flags.
"""

import time
from fastapi import APIRouter
from pydantic import BaseModel

from app_state import state, state_lock
from modules.persistence import ASR_PATH, persist
from pipeline import cleaning_pipeline

import os

router = APIRouter(prefix="/calibrate")


class CalibrateReq(BaseModel):
    duration_s: float = 30.0


@router.post("/start")
def calibrate_start(req: CalibrateReq):
    with state_lock:
        state.baseline_cal.active = True
        state.baseline_cal.remaining_s = req.duration_s
        state.baseline_cal.duration_s = req.duration_s
        state.baseline_cal.started_at = time.time()
        state.baseline_cal.samples = []
        state.baseline_cal.eeg_chunks = []
    return {"ok": True, "duration_s": req.duration_s}


@router.post("/reset")
def calibrate_reset():
    """Wipe baseline + un-fit ASR (in memory AND on disk). Frontend uses
    this to start over."""
    with state_lock:
        state.baseline = None
        state.asr_fitted = False
        state.baseline_cal.active = False
        state.baseline_cal.remaining_s = 0.0
        state.baseline_cal.duration_s = 0.0
        state.baseline_cal.started_at = None
        state.baseline_cal.samples = []
        state.baseline_cal.eeg_chunks = []
    cleaning_pipeline.reset()
    # Drop the saved ASR pickle so a restart doesn't restore the old fit.
    try:
        if os.path.exists(ASR_PATH):
            os.remove(ASR_PATH)
    except OSError as e:
        print(f"[calibrate] could not delete {ASR_PATH}: {e}")
    persist()
    return {"ok": True}
