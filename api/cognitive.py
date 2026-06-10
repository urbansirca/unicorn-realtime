"""Cognitive metrics + bandpower runtime configuration.

The cognitive metric outputs themselves are computed in the pipeline worker and
shipped in the WS payload as `cognitive` / `bandpower`. This router only owns
the input-selection toggle — a single setting since both consumers operate on
the same per-window EEG.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from app_state import state, state_lock
from modules.persistence import persist

router = APIRouter(prefix="/cognitive")


class CognitiveInputReq(BaseModel):
    input: str   # "clean" | "raw"


@router.post("/input")
def set_cognitive_input(req: CognitiveInputReq):
    """Toggle bandpower + cognitive_metrics input between fully-cleaned EEG
    and HP-only raw. Both metrics share the toggle because they're computed
    from the same window per tick."""
    if req.input not in ("clean", "raw"):
        return {"ok": False, "error": "input must be 'clean' or 'raw'"}
    with state_lock:
        state.cognitive_input = req.input
    persist()
    return {"ok": True, "input": req.input}
