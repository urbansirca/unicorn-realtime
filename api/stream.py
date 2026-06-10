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
            "ssvep_input": state.ssvep.input,
            "cognitive_input": state.cognitive_input,
            "status": asdict(state.status),
            "electrodes": ELECTRODES,
            "fs": FS,
            "n_eeg": N_EEG,
        }
        state.eeg_new = []
        state.eeg_clean_new = []
    return payload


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
