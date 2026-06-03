"""Project-wide constants and frozen configuration objects.

This module is import-only: nothing here mutates at runtime. Mutable shared
state lives in `app_state.py`. Config classes are `frozen=True` dataclasses so
they hash, can be passed around safely, and can't be accidentally edited at
runtime — change defaults here, not in callers.
"""

from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Hardware constants
# ---------------------------------------------------------------------------

FS = 250          # Unicorn native sample rate (Hz)
N_EEG = 8         # EEG = first 8 channels of the LSL stream; rest are accel/gyro/etc.

# Unicorn's 8 EEG electrodes in hardware (slot) order: index i in any
# (n_eeg, n_samples) buffer corresponds to ELECTRODES[i].
ELECTRODES = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]

# Index groups into ELECTRODES used by cognitive_metrics() in bandpower.py.
FRONTAL = [0]          # Fz
PARIETAL = [4]         # Pz
OCCIPITAL = [5, 6, 7]  # PO7, Oz, PO8

# Standard EEG bands (Hz). Used by bandpower.py and downstream UI.
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


# ---------------------------------------------------------------------------
# Realtime pipeline timing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PipelineConfig:
    """Timing parameters for the LSL -> buffer -> inference loop.

    `buffer_sec` sets the ring-buffer length; must be >= `window_sec` so a
    full inference window is always available once the buffer is primed.

    `window_sec` is the window size every classifier sees (MI/SSVEP/bandpower).
    Changing it cascades: WIN_SAMPLES changes, the cued MI calibration record
    duration is locked to it (so trial windows match runtime windows), and
    most classifiers will need re-training if they were tuned for a specific
    window length.

    `infer_stride_s` is how often we run inference (independent from how often
    the LSL pull yields data — pulls are much faster). Lower = more responsive
    UI, more CPU.

    `ws_fps` is the WebSocket broadcast rate to the frontend. Inference can
    still run faster or slower than this; the WS just snapshots the latest
    `state` at this rate.
    """
    buffer_sec: int = 5
    window_sec: int = 4
    infer_stride_s: float = 1.0
    ws_fps: int = 10

    @property
    def win_samples(self) -> int:
        return self.window_sec * FS


@dataclass(frozen=True)
class MICalConfig:
    """Phase durations for the cued MI (Riemannian) calibration protocol.

    The protocol cycles `cue -> record -> rest` per trial. The classifier is
    fitted on the `record` window only, so `record_dur` MUST equal the runtime
    inference window (`PipelineConfig.window_sec`) — otherwise calibration and
    inference see different window lengths and the covariance distributions
    don't match. `record_dur=None` means "inherit from PipelineConfig at runtime".
    """
    cue_dur: float = 2.0           # instruction shown; user prepares
    rest_dur: float = 2.0          # relax between trials
    # record_dur is resolved at runtime from PipelineConfig.window_sec.

    default_preset: str = "ku_mi"  # initial MI preset loaded at boot


@dataclass(frozen=True)
class SSVEPConfig:
    """SSVEP stimulus frequencies and CCA gating defaults.

    `freqs` is the set of flicker frequencies the frontend renders and the
    classifier matches against (one canonical correlation per target). The
    20 Hz target replaced 15 Hz because 15 was the 2nd harmonic of 7.5 and
    they were getting confused.

    `default_window_s` can be shorter than the inference window for faster
    UI response (CCA only needs ~1 s for strong responses), at the cost of
    noisier decisions on weaker responses.

    `default_threshold` is the minimum max-CCA correlation required to emit
    a prediction. Below it the system emits 'no selection' rather than
    guessing the highest of several weak correlations.
    """
    freqs: tuple[float, ...] = (7.5, 8.57, 12.0, 20.0)
    default_window_s: float = 4.0
    default_threshold: float = 0.2


@dataclass(frozen=True)
class P300Config:
    """4-button P300 oddball selector.

    Each "trial" (calibration) or "selection" (runtime) consists of
    `rounds_per_trial * n_targets` flashes — every target flashes once
    per round in a randomized order. The frontend drives the schedule
    and POSTs each onset; the backend stamps arrival with `local_clock()`
    and retro-slices the EEG ring buffer once enough post-stim samples
    have landed.

    Epoch window: [-pre_ms, post_ms] relative to flash onset. The pre
    segment is used for per-epoch baseline subtraction; `post_ms=800`
    captures the rising edge, peak (~300 ms), and trailing return.

    Bandpass is intentionally narrow — P300 lives below ~10 Hz, so
    keeping higher frequencies in just hurts the LDA signal-to-noise.

    `channels` are indices into ELECTRODES — Cz/Pz/Oz is the canonical
    P300 montage (parietal/central midline).

    `fs_downsampled` shrinks the feature vector before LDA: at 32 Hz
    the 800 ms post-window is ~26 samples × 3 channels = ~78 features,
    enough to capture P300 morphology without overfitting on the small
    calibration set.
    """
    n_targets: int = 4
    rounds_per_trial: int = 5
    trials_per_target_calibrate: int = 2
    pre_ms: float = 100.0
    post_ms: float = 800.0
    band: tuple[float, float] = (0.5, 12.0)
    fs_downsampled: int = 32
    channels: tuple[int, ...] = (2, 4, 6)   # Cz, Pz, Oz (indices into ELECTRODES)
    cue_dur: float = 2.0
    rest_dur: float = 1.5
    epoch_slack_s: float = 0.15
    weights_path: str = "weights/p300_lda.pkl"


@dataclass(frozen=True)
class MISmoothingConfig:
    """Default output-side stabilization for MI predictions.

    Smoothing is OFF by default — when ON, the probability vector is EMA-
    smoothed and a margin gate is applied (top class must beat second by
    `gate_margin`, else the label becomes '—'). The two are coupled: gating
    raw flickery probs would just flicker the label.
    """
    smooth: bool = False
    ema_alpha: float = 0.35
    gate_margin: float = 0.15


# Singleton instances — import these, don't re-instantiate.
PIPELINE = PipelineConfig()
MI_CAL = MICalConfig()
SSVEP = SSVEPConfig()
MI_SMOOTHING = MISmoothingConfig()
P300 = P300Config()
