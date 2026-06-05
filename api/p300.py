"""P300 endpoints: stim ingest, calibration control, runtime selection.

The frontend drives the flash schedule and POSTs each onset to `/p300/stim`.
The backend stamps arrival time with `pylsl.local_clock()` and queues the
event; the pipeline worker drains the queue once enough post-stim samples
have landed in the EEG ring buffer.
"""

import os
import time

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel
from pylsl import local_clock

from app_state import (
    P300StimEvent,
    p300_holder,
    p300_lock,
    state,
    state_lock,
)
from config import P300
from modules.persistence import persist

router = APIRouter(prefix="/p300")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class P300StimReq(BaseModel):
    target_id: int


class P300CalStartReq(BaseModel):
    trials_per_target: int = P300.trials_per_target_calibrate


class P300RunStartReq(BaseModel):
    rounds: int = P300.rounds_per_trial


# ---------------------------------------------------------------------------
# Stim ingest
# ---------------------------------------------------------------------------

@router.post("/stim")
def p300_stim(req: P300StimReq):
    """Record a flash onset. The worker thread picks this up and epochs it
    once the post-stim window has elapsed.

    Returns the assigned t_stim so the frontend can correlate, plus the
    routing decision (calibrate, run, or dropped).
    """
    t = local_clock()
    tid = int(req.target_id)
    with state_lock:
        cal = state.p300_cal
        run = state.p300_run
        if cal.active and cal.phase == "flashing":
            cal.internal.pending.append(P300StimEvent(
                t_stim=t,
                target_id=tid,
                cued_target=cal.current_target,
                mode="calibrate",
            ))
            return {"ok": True, "routed": "calibrate", "t_stim": t}
        if run.active and run.phase == "flashing":
            run.internal.pending.append(P300StimEvent(
                t_stim=t,
                target_id=tid,
                cued_target=None,
                mode="run",
            ))
            return {"ok": True, "routed": "run", "t_stim": t}
    return {"ok": True, "routed": "dropped", "t_stim": t}


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

@router.post("/calibrate/start")
def p300_calibrate_start(req: P300CalStartReq):
    trials_per_target = max(1, int(req.trials_per_target))
    n_targets = P300.n_targets
    total_trials = trials_per_target * n_targets
    flashes_per_trial = P300.rounds_per_trial * n_targets

    with state_lock:
        if state.p300_cal.active:
            return {"ok": False, "error": "p300 calibration already running"}
        if state.p300_run.active:
            return {"ok": False, "error": "stop the selection run first"}

        rng = np.random.default_rng()
        seq = np.repeat(np.arange(n_targets), trials_per_target)
        rng.shuffle(seq)

        cal = state.p300_cal
        cal.active = True
        cal.phase = "cue"
        cal.phase_remaining_s = P300.cue_dur
        cal.trial_idx = 0
        cal.total_trials = int(total_trials)
        cal.current_target = int(seq[0])
        cal.flashes_received = 0
        cal.flashes_per_trial = int(flashes_per_trial)
        cal.n_targets = n_targets
        cal.cv_accuracy = None
        cal.target_recall = None
        cal.n_target = 0
        cal.n_nontarget = 0
        cal.error = None
        cal.internal.seq = seq.tolist()
        cal.internal.epochs = []
        cal.internal.labels = []
        cal.internal.pending = []
        cal.internal.phase_start = time.time()
        cal.internal.phase_dur = P300.cue_dur
        cal.internal.fit_started = False
    print(f"[p300-cal] start: {trials_per_target}/target × {n_targets} = "
          f"{total_trials} trials, {flashes_per_trial} flashes/trial")
    return {"ok": True, "total_trials": int(total_trials),
            "flashes_per_trial": int(flashes_per_trial)}


@router.post("/calibrate/stop")
def p300_calibrate_stop():
    with state_lock:
        cal = state.p300_cal
        cal.active = False
        cal.phase = "idle"
        cal.phase_remaining_s = 0.0
        cal.current_target = None
        cal.flashes_received = 0
        cal.internal.seq = []
        cal.internal.epochs = []
        cal.internal.labels = []
        cal.internal.pending = []
        cal.internal.fit_started = False
    return {"ok": True}


@router.post("/calibrate/reset")
def p300_calibrate_reset():
    """Delete the weights file and clear fitted state. The next calibration
    starts from scratch."""
    try:
        if os.path.exists(P300.weights_path):
            os.remove(P300.weights_path)
    except OSError as e:
        return {"ok": False, "error": f"could not delete weights: {e}"}
    with p300_lock:
        p300_holder.model = None
    with state_lock:
        state.p300_cal.fitted = False
        state.p300_cal.cv_accuracy = None
        state.p300_cal.target_recall = None
        state.p300_cal.phase = "idle"
    persist()
    return {"ok": True}


# ---------------------------------------------------------------------------
# Runtime selection
# ---------------------------------------------------------------------------

@router.post("/run/start")
def p300_run_start(req: P300RunStartReq):
    with p300_lock:
        if p300_holder.model is None:
            return {"ok": False, "error": "no fitted P300 classifier — calibrate first"}
    rounds = max(1, int(req.rounds))
    n_targets = P300.n_targets
    flashes_per_selection = rounds * n_targets
    with state_lock:
        if state.p300_run.active:
            return {"ok": False, "error": "selection already running"}
        if state.p300_cal.active:
            return {"ok": False, "error": "calibration is active"}
        run = state.p300_run
        run.active = True
        run.phase = "flashing"
        run.flashes_received = 0
        run.flashes_per_selection = flashes_per_selection
        run.n_targets = n_targets
        run.selected_target = None
        run.scores = [0.0] * n_targets
        run.internal.pending = []
    return {"ok": True, "flashes_per_selection": flashes_per_selection}


@router.post("/run/stop")
def p300_run_stop():
    with state_lock:
        run = state.p300_run
        run.active = False
        run.phase = "idle"
        run.flashes_received = 0
        run.selected_target = None
        run.scores = []
        run.internal.pending = []
    return {"ok": True}
