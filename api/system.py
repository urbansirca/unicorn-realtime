"""GET / — static boot config the frontend needs at startup."""

from fastapi import APIRouter

from config import ELECTRODES, FS, N_EEG
from app_state import state, model_holder
from modules.mi import PRESETS

router = APIRouter()


@router.get("/")
def root():
    return {
        "ok": True,
        "fs": FS,
        "n_eeg": N_EEG,
        "electrodes": ELECTRODES,
        "ssvep_freqs": list(state.ssvep.freqs),
        "mi_preset": model_holder.preset,
        "mi_presets": {name: cfg["classes"] for name, cfg in PRESETS.items()},
    }
