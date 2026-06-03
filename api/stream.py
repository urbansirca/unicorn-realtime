"""WebSocket /ws — periodic state snapshot to the frontend.

The payload shape is the only contract between the backend and the React
frontend. Changing it requires a coordinated frontend update.
"""

import asyncio
from dataclasses import asdict
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from config import ELECTRODES, FS, N_EEG, PIPELINE
from app_state import state, state_lock, model_holder
from modules.mi import PRESETS

router = APIRouter()


@router.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    ws_period = 1.0 / PIPELINE.ws_fps
    try:
        while True:
            await asyncio.sleep(ws_period)
            payload = _build_payload()
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass


def _build_payload() -> dict:
    """Snapshot AppState into the JSON payload shape the frontend expects.

    Held under `state_lock` for the duration of the snapshot. Per-tick
    streaming buffers (eeg_new, eeg_clean_new) are drained here.
    """
    with state_lock:
        cog = state.cognitive
        baseline = state.baseline
        cognitive_z = None
        if baseline and cog:
            cognitive_z = {
                k: (cog[k] - baseline["mean"][k]) / baseline["std"][k]
                for k in cog
            }

        payload = {
            "eeg_new": state.eeg_new,
            "eeg_clean_new": state.eeg_clean_new,
            "bandpower": state.bandpower,
            "cognitive": cog,
            "cognitive_z": cognitive_z,
            "baseline": baseline,
            "calibration": {
                "active": state.baseline_cal.active,
                "remaining_s": state.baseline_cal.remaining_s,
                "duration_s": state.baseline_cal.duration_s,
            },
            "asr_fitted": state.asr_fitted,
            "mi": state.mi.latest,
            "mi_preset": model_holder.preset,
            "mi_presets": {name: cfg["classes"] for name, cfg in PRESETS.items()},
            "mi_settings": {"smooth": state.mi.smooth},
            "mi_cal": _mi_cal_public(),
            "ssvep": state.ssvep.latest,
            "ssvep_window_s": state.ssvep.window_s,
            "ssvep_threshold": state.ssvep.threshold,
            "p300_cal": _p300_cal_public(),
            "p300_run": _p300_run_public(),
            "status": asdict(state.status),
            "electrodes": ELECTRODES,
            "fs": FS,
            "n_eeg": N_EEG,
        }
        state.eeg_new = []
        state.eeg_clean_new = []
    return payload


def _p300_cal_public() -> dict:
    """P300 calibration state minus the .internal buffers."""
    cal = state.p300_cal
    return {
        "active": cal.active,
        "phase": cal.phase,
        "phase_remaining_s": cal.phase_remaining_s,
        "trial_idx": cal.trial_idx,
        "total_trials": cal.total_trials,
        "current_target": cal.current_target,
        "flashes_received": cal.flashes_received,
        "flashes_per_trial": cal.flashes_per_trial,
        "n_targets": cal.n_targets,
        "fitted": cal.fitted,
        "cv_accuracy": cal.cv_accuracy,
        "target_recall": cal.target_recall,
        "n_target": cal.n_target,
        "n_nontarget": cal.n_nontarget,
        "error": cal.error,
    }


def _p300_run_public() -> dict:
    """P300 runtime selection state minus the .internal buffers."""
    run = state.p300_run
    return {
        "active": run.active,
        "phase": run.phase,
        "flashes_received": run.flashes_received,
        "flashes_per_selection": run.flashes_per_selection,
        "n_targets": run.n_targets,
        "selected_target": run.selected_target,
        "scores": run.scores,
    }


def _mi_cal_public() -> dict:
    """MICalibrationState minus the .internal buffers (which the UI never sees)."""
    cal = state.mi_cal
    return {
        "active": cal.active,
        "phase": cal.phase,
        "phase_remaining_s": cal.phase_remaining_s,
        "trial_idx": cal.trial_idx,
        "total_trials": cal.total_trials,
        "current_label": cal.current_label,
        "trials_per_class": cal.trials_per_class,
        "classes": cal.classes,
        "fitted": cal.fitted,
        "fit_results": cal.fit_results,
        "error": cal.error,
    }
