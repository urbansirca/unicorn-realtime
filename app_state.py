"""Shared mutable runtime state for the realtime EEG server.

One process holds:
  - A background LSL worker thread (pipeline.py) producing inference results.
  - FastAPI HTTP handlers mutating configuration in response to UI actions.
  - An async WebSocket task snapshotting state for the frontend.

Every read or write to `state` or `model_holder` from any of those must go
through `state_lock` / `model_lock` respectively. The locks are coarse on
purpose — fine-grained locking would be a premature optimization at this scale.

Naming convention: dataclass fields with leading underscore are internal to
the worker and not exposed over the WebSocket. The WS serializer in
`api/stream.py` is what enforces that filter.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any

from config import MI_SMOOTHING, SSVEP


# ---------------------------------------------------------------------------
# LSL / stream status
# ---------------------------------------------------------------------------

@dataclass
class StatusState:
    """LSL connection metadata and rolling stream stats.

    `battery` is read from channel 14 of the Unicorn stream (last sample's
    value, refreshed each chunk). `samples_seen` is cumulative since process
    start — used by the frontend to detect stalled streams.
    """
    battery: float | None = None
    samples_seen: int = 0
    connected: bool = False
    stream_name: str | None = None


# ---------------------------------------------------------------------------
# Baseline calibration (z-score + ASR fit)
# ---------------------------------------------------------------------------

@dataclass
class BaselineCalibrationState:
    """Tracks an in-progress baseline calibration.

    During calibration we collect two things in parallel:
      1. cognitive_metrics() outputs per inference tick -> aggregated to
         per-metric mean/std for later z-scoring (AppState.baseline).
      2. the trailing stride of cleaned EEG per tick -> concatenated and used
         to fit the ASR subspace (AppState.asr_fitted flips to True after).

    Both are finalized when `remaining_s` hits zero in the worker loop.
    """
    active: bool = False
    remaining_s: float = 0.0
    duration_s: float = 0.0
    started_at: float | None = None
    samples: list[dict[str, float]] = field(default_factory=list)
    eeg_chunks: list[Any] = field(default_factory=list)  # list of np.ndarray (n_eeg, n_samples)


# ---------------------------------------------------------------------------
# Cued MI calibration (Riemannian classifier)
# ---------------------------------------------------------------------------

@dataclass
class MICalInternal:
    """Trial buffers and phase timing for the cued MI protocol.

    Lives separately from the public fields so the WS serializer can include
    `MICalibrationState` wholesale while excluding `.internal`. Keeps the
    public/private split structural rather than relying on naming conventions.
    """
    seq: list[int] = field(default_factory=list)               # int labels per trial (shuffled at start)
    trials_X_clean: list[Any] = field(default_factory=list)    # (n_ch, n_samples) windows, fully cleaned
    trials_X_raw: list[Any] = field(default_factory=list)      # (n_ch, n_samples) windows, HP-only
    trials_y: list[int] = field(default_factory=list)          # labels parallel to trials_X_*
    phase_start: float | None = None                           # time.time() at current phase entry
    phase_dur: float = 0.0                                     # duration of the current phase
    fit_started: bool = False                                  # guards against double-fit


@dataclass
class MICalibrationState:
    """Cued MI calibration controller for the Riemannian classifier.

    Walks the user through a `cue -> record -> rest` cycle per trial, recording
    one EEG window per trial. After all trials complete, the worker fits two
    classifiers from the same trial set:
      - 'clean': covariances of fully-cleaned (HP+ZapLine+IMU+ASR) windows.
      - 'raw':   covariances of HP-only windows (diagnostic — bypasses ZapLine,
                 IMU regression, and ASR).
    The user can then compare cross-validated accuracies and pick whichever
    generalizes better.
    """
    active: bool = False
    phase: str = "idle"             # idle | cue | record | rest | fitting | done | error
    phase_remaining_s: float = 0.0
    trial_idx: int = 0
    total_trials: int = 0
    current_label: str | None = None     # human-readable label of the current trial
    trials_per_class: int = 0
    classes: list[str] = field(default_factory=list)
    fitted: dict[str, bool] = field(default_factory=lambda: {"clean": False, "raw": False})
    fit_results: dict[str, Any] = field(default_factory=lambda: {"clean": None, "raw": None})
    error: str | None = None
    internal: MICalInternal = field(default_factory=MICalInternal)


# ---------------------------------------------------------------------------
# MI prediction state (smoothing + latest output)
# ---------------------------------------------------------------------------

@dataclass
class MIPredictionState:
    """Active MI preset, output-stabilization settings, and last prediction.

    `preset` mirrors `ModelHolder.preset` for read-only consumers (the truth
    lives in ModelHolder, but mirroring it here saves a cross-lock fetch
    during WS serialization).

    Smoothing fields are runtime-tunable; defaults come from `MI_SMOOTHING`
    in config.py.
    """
    preset: str = "riemann_clean"
    smooth: bool = MI_SMOOTHING.smooth
    ema_alpha: float = MI_SMOOTHING.ema_alpha
    gate_margin: float = MI_SMOOTHING.gate_margin
    latest: dict[str, Any] | None = None   # {class, probs, preset, classes, gated}


# ---------------------------------------------------------------------------
# SSVEP state (config + latest output)
# ---------------------------------------------------------------------------

@dataclass
class SSVEPState:
    """SSVEP CCA config + latest classification output.

    `window_s` is independent from PipelineConfig.window_sec — clamped to
    [1.0, window_sec] by the setter endpoint. Shorter = faster response,
    noisier picks.

    `threshold` gates max-CCA correlation; below it `latest.predicted_freq`
    is None ("no selection") rather than the argmax of weak correlations.

    `input` selects which signal CCA consumes: "clean" = full HP+ZapLine+
    IMU+ASR pipeline output, "raw" = HP-only (mirrors the riemann_raw MI
    variant). Useful for A/B-testing whether the cleaning pipeline is
    helping or hurting CCA performance.
    """
    freqs: list[float] = field(default_factory=lambda: list(SSVEP.freqs))
    window_s: float = SSVEP.default_window_s
    threshold: float = SSVEP.default_threshold
    input: str = "clean"                   # "clean" | "raw"
    latest: dict[str, Any] | None = None   # {freqs, corrs, predicted_freq, max_corr}


# ---------------------------------------------------------------------------
# Aggregate app state
# ---------------------------------------------------------------------------

@dataclass
class AppState:
    """All shared mutable state.

    Sub-objects are dataclasses; top-level fields are either flat outputs of
    the pipeline (bandpower, cognitive, baseline) or per-tick buffers drained
    by the WS handler (eeg_new, eeg_clean_new).

    Every access from worker or HTTP code must hold the `state_lock` module-
    level lock below. The dataclass itself is not thread-safe.
    """
    status: StatusState = field(default_factory=StatusState)
    baseline_cal: BaselineCalibrationState = field(default_factory=BaselineCalibrationState)
    mi_cal: MICalibrationState = field(default_factory=MICalibrationState)
    mi: MIPredictionState = field(default_factory=MIPredictionState)
    ssvep: SSVEPState = field(default_factory=SSVEPState)

    # Latest pipeline outputs (overwritten each inference tick).
    bandpower: dict[str, list[float]] | None = None   # {band: per-channel power}
    cognitive: dict[str, float] | None = None         # {metric: value}
    baseline: dict[str, Any] | None = None            # {mean: {metric: v}, std: {metric: v}}
    asr_fitted: bool = False                          # True after PreprocessPipeline.fit() succeeds

    # Input selector for bandpower + cognitive_metrics (both share the same
    # window, so one toggle controls both). "clean" = full HP+ZapLine+IMU+ASR
    # output; "raw" = HP-only. Lives at AppState top-level rather than in a
    # CognitiveState class because the matching outputs (bandpower, cognitive,
    # baseline) are already flat fields here.
    cognitive_input: str = "clean"                    # "clean" | "raw"

    # Per-tick streaming buffers — appended by the worker, drained by the WS
    # handler. List-of-list-of-float so they JSON-serialize directly.
    eeg_new: list[list[float]] = field(default_factory=list)
    eeg_clean_new: list[list[float]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# MI model holder
# ---------------------------------------------------------------------------

@dataclass
class ModelHolder:
    """Holds the currently loaded MI model.

    The worker thread reads `.model` each inference; the HTTP endpoint can
    swap it under `model_lock`. Python attribute assignment is atomic, so
    the worker never observes a torn (half-swapped) state — the lock only
    serializes concurrent swaps.

    Separate from AppState because the model object is heavy (torch / sklearn
    pickles), single-writer, and would force the much-finer-grained
    `state_lock` to be held during model loads otherwise.
    """
    model: Any = None
    preset: str = "riemann_clean"


# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

state: AppState = AppState()
state_lock: threading.Lock = threading.Lock()

model_holder: ModelHolder = ModelHolder()
model_lock: threading.Lock = threading.Lock()

stop_event: threading.Event = threading.Event()


# Riemann preset metadata pulled from modules.mi.PRESETS at import time so
# api/ and pipeline can branch on input variant without re-importing PRESETS
# everywhere. (PRESETS itself is a static dict in modules/mi.py.)
def _seed_mi_cal_from_disk() -> None:
    """Initialize mi_cal.classes + .fitted based on which weight files exist."""
    from modules.mi import PRESETS
    classes = list(PRESETS["riemann_clean"]["classes"])  # ["none", "left", "right"]
    state.mi_cal.classes = classes
    state.mi_cal.fitted = {
        "clean": os.path.exists(PRESETS["riemann_clean"]["weights"]),
        "raw":   os.path.exists(PRESETS["riemann_raw"]["weights"]),
    }


_seed_mi_cal_from_disk()


def _restore_persisted_state() -> None:
    """Apply saved settings + calibration metadata from disk.

    Runs once at module load, after the `_seed_*_from_disk` helpers have
    set the "is there a weights file" booleans. This pass layers on top
    the *values* (CV accuracies, baseline dict, user-tweaked sliders).

    The MI preset is restored here too, so that the worker thread loads
    the correct model variant when it starts.
    """
    from modules.persistence import restore
    data = restore()
    if not data:
        return
    s = data.get("settings", {})
    if s.get("mi_preset"):
        model_holder.preset = s["mi_preset"]
        state.mi.preset = s["mi_preset"]
    if "mi_smooth" in s:       state.mi.smooth        = bool(s["mi_smooth"])
    if "mi_ema_alpha" in s:    state.mi.ema_alpha     = float(s["mi_ema_alpha"])
    if "mi_gate_margin" in s:  state.mi.gate_margin   = float(s["mi_gate_margin"])
    if "ssvep_window_s" in s:  state.ssvep.window_s   = float(s["ssvep_window_s"])
    if "ssvep_threshold" in s: state.ssvep.threshold  = float(s["ssvep_threshold"])
    if "ssvep_input" in s:     state.ssvep.input      = str(s["ssvep_input"])
    if "cognitive_input" in s: state.cognitive_input  = str(s["cognitive_input"])
    if s.get("ssvep_freqs"):   state.ssvep.freqs      = [float(f) for f in s["ssvep_freqs"]]

    if data.get("baseline"):   state.baseline         = data["baseline"]

    mc = data.get("mi_cal", {})
    if "fitted" in mc:       state.mi_cal.fitted      = mc["fitted"]
    if "fit_results" in mc:  state.mi_cal.fit_results = mc["fit_results"]
    if "classes" in mc and mc["classes"]:
        state.mi_cal.classes = list(mc["classes"])

    print("[persist] state restored from disk")


_restore_persisted_state()
