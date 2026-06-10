"""Motor Imagery classifier registry.

After the NeuroRVQ removal, the only MI classifier in this project is the
Riemannian MDM (mean covariance per class, distance on the SPD manifold).
Two variants are fitted side-by-side during calibration:

  - riemann_clean: covariances of fully-cleaned (HP + ZapLine + IMU + ASR) windows.
  - riemann_raw  : covariances of HP-only windows (diagnostic — bypasses the
                   ASR + IMU stages, useful to check whether cleaning helps).

`load_model(preset)` returns the fitted RiemannMI instance from disk.
The model exposes `.predict(eeg_window) -> (class_idx, probs)` and
`.classes -> list[str]`.
"""
from __future__ import annotations

from modules.riemann_mi import RiemannMI


# Channels reflect what each checkpoint was finetuned on — the names drive the
# spatial-embedding lookup, so they must match training. The Unicorn hardware
# emits Fz/C3/Cz/C4/Pz/PO7/Oz/PO8 in slot order.
PRESETS = {
    "riemann_clean": {
        "kind": "riemann",
        "input": "clean",   # uses HP + IMU regression + (fitted) subspace cleaner
        "weights": "weights/riemann_mi_clean.pkl",
        "classes": ["none", "left", "right"],
    },
    "riemann_raw": {
        "kind": "riemann",
        "input": "raw",     # uses HP-only (no IMU regression, no subspace cleaner)
        "weights": "weights/riemann_mi_raw.pkl",
        "classes": ["none", "left", "right"],
    },
}

DEFAULT_PRESET = "riemann_clean"


def load_model(preset: str = DEFAULT_PRESET):
    """Load a Riemann MI model by preset name."""
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; available: {list(PRESETS)}")
    cfg = PRESETS[preset]
    m = RiemannMI.load(cfg["weights"])
    m.preset = preset
    return m
