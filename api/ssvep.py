"""SSVEP runtime configuration endpoints."""

from fastapi import APIRouter
from pydantic import BaseModel

from config import PIPELINE
from app_state import state, state_lock
from modules.persistence import persist

router = APIRouter(prefix="/ssvep")


class SSVEPWindowReq(BaseModel):
    window_s: float


class SSVEPThresholdReq(BaseModel):
    threshold: float


class SSVEPInputReq(BaseModel):
    input: str   # "clean" | "raw"


@router.post("/window")
def set_ssvep_window(req: SSVEPWindowReq):
    # Clamp to [1.0, window_sec]: shorter than 1s makes CCA unstable; longer
    # than the inference window isn't available without enlarging the buffer.
    win = max(1.0, min(float(req.window_s), float(PIPELINE.window_sec)))
    with state_lock:
        state.ssvep.window_s = win
    persist()
    return {"ok": True, "window_s": win}


@router.post("/threshold")
def set_ssvep_threshold(req: SSVEPThresholdReq):
    # Clamp to [0, 1]. CCA r is bounded [0, 1] in magnitude.
    th = max(0.0, min(float(req.threshold), 1.0))
    with state_lock:
        state.ssvep.threshold = th
    persist()
    return {"ok": True, "threshold": th}


@router.post("/input")
def set_ssvep_input(req: SSVEPInputReq):
    """Toggle CCA input between fully-cleaned EEG and HP-only raw."""
    if req.input not in ("clean", "raw"):
        return {"ok": False, "error": "input must be 'clean' or 'raw'"}
    with state_lock:
        state.ssvep.input = req.input
    persist()
    return {"ok": True, "input": req.input}
