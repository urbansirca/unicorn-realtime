"""Simple PSD bandpower metrics for focus / workload / relaxation.

These are *relative* indicators: the absolute value varies per person and session,
but changes within a session are informative. For a real classifier you'd record a
short baseline and track deviation; for a live demo, just watch them move.
"""

import numpy as np
from scipy.signal import welch
from config import BANDS, FRONTAL, PARIETAL, OCCIPITAL

_EPS = 1e-10

def bandpowers(eeg, fs):
    """eeg: (n_channels, n_samples). Returns {band: (n_channels,) mean power}."""
    nperseg = min(int(fs), eeg.shape[-1])
    freqs, psd = welch(eeg, fs=fs, nperseg=nperseg, axis=-1)
    out = {}
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        out[name] = psd[:, mask].mean(axis=-1)
    return out


def cognitive_metrics(eeg, fs):
    """eeg: (n_channels, n_samples) at native rate. Returns a dict of ratios."""
    bp = bandpowers(eeg, fs)
    theta_f = bp["theta"][FRONTAL].mean()
    beta_f = bp["beta"][FRONTAL].mean()
    alpha_p = bp["alpha"][PARIETAL].mean()
    alpha_o = bp["alpha"][OCCIPITAL].mean()
    return {
        # Pope engagement index: higher = more engaged / focused
        "engagement": float(bp["beta"].mean() / (bp["alpha"].mean() + bp["theta"].mean() + _EPS)),
        # frontal theta/beta: higher = less attentive (used in ADHD research)
        "theta_beta_frontal": float(theta_f / (beta_f + _EPS)),
        # workload: frontal theta rises, parietal alpha drops, so ratio rises with load
        "cognitive_load": float(theta_f / (alpha_p + _EPS)),
        # posterior alpha: high when relaxed / eyes closed (Berger effect)
        "posterior_alpha": float(alpha_o),
    }
