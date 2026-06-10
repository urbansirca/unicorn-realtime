"""LSL → buffer → inference loop.

Runs in a single background thread spawned by the FastAPI lifespan handler.
Pulls samples from LSL, maintains a ring buffer, and on a fixed stride runs:
  - clean_pipeline (HP + ZapLine + IMU regression + ASR-if-fitted)
  - bandpower + cognitive_metrics
  - SSVEP CCA
  - MI inference (Riemannian)

Every shared-state read/write goes through `state_lock` from app_state.
Inference errors are caught and logged so a single bad window doesn't kill
the worker.
"""

from __future__ import annotations

import os
import time
import numpy as np
from pylsl import StreamInlet, resolve_byprop

from config import FS, N_EEG, PIPELINE, MI_CAL
from app_state import (
    state, state_lock,
    model_holder, model_lock,
    stop_event,
)
from modules.bandpower import bandpowers, cognitive_metrics
from modules.clean_pipeline import PreprocessPipeline, clean_window, hp_filter
from modules.mi import PRESETS, load_model
from modules.persistence import ASR_PATH, persist
from modules.ssvep import SSVEPClassifier


# Cleaning pipeline shared between worker and the baseline-calibrate endpoint
# (which calls .fit() after the calibration window completes). Module-level
# so the API layer can `from pipeline import cleaning_pipeline` to reset it.
cleaning_pipeline = PreprocessPipeline(fs=FS, asr_cutoff=5.0)


def pipeline_worker() -> None:
    """Pull from LSL, fill ring buffer, run all predictors on a stride."""
    win_samples = PIPELINE.win_samples
    infer_samples = int(PIPELINE.infer_stride_s * FS)
    # MI cal record duration equals the inference window so calibration trials
    # are length-matched to runtime windows (covariance shape match).
    mi_cal_record_dur = float(PIPELINE.window_sec)

    print("[pipeline] resolving LSL stream...")
    streams = resolve_byprop("type", "EEG", timeout=10)
    if not streams:
        print("[pipeline] no EEG stream found")
        return
    inlet = StreamInlet(streams[0])
    info = inlet.info()
    n_ch = info.channel_count()
    print(f"[pipeline] connected: {info.name()} @ {info.nominal_srate()} Hz")

    with state_lock:
        state.status.connected = True
        state.status.stream_name = info.name()

    buffer = np.zeros((PIPELINE.buffer_sec * FS, n_ch), dtype=np.float32)
    samples_seen = 0
    since_last_infer = 0

    # Restore the ASR cleaning state if a saved one exists. Mutates the
    # module-level `cleaning_pipeline` in place so other modules that
    # imported it via `from pipeline import cleaning_pipeline` keep the
    # same object reference.
    if os.path.exists(ASR_PATH):
        try:
            cleaning_pipeline.restore(ASR_PATH)
            with state_lock:
                state.asr_fitted = True
            print(f"[pipeline] ASR state restored from {ASR_PATH}")
        except Exception as e:
            print(f"[pipeline] ASR restore failed: {e}")

    # Try to load the MI model. On a fresh install (no calibration yet) the
    # weights file doesn't exist — that's fine, we just leave model=None and
    # the inference branch below skips MI until the user calibrates.
    print(f"[pipeline] loading MI model (preset={model_holder.preset})...")
    with model_lock:
        if model_holder.model is None:
            for candidate in (model_holder.preset, MI_CAL.default_preset):
                try:
                    model_holder.model = load_model(candidate)
                    model_holder.preset = candidate
                    with state_lock:
                        state.mi.preset = candidate
                    break
                except Exception as e:
                    print(f"[pipeline] could not load preset '{candidate}': {e}")
            if model_holder.model is None:
                print("[pipeline] no MI model loaded — run MI calibration to fit one")
    ssvep_clf = SSVEPClassifier(list(state.ssvep.freqs), FS, channels=[4, 5, 6, 7])
    print("[pipeline] running")

    # EMA state for MI smoothing. Reset on preset switch (class count may change).
    ema_probs: np.ndarray | None = None
    last_preset: str | None = None

    while not stop_event.is_set():
        chunk, _ = inlet.pull_chunk(timeout=0.1, max_samples=250)
        if not chunk:
            continue
        arr = np.asarray(chunk, dtype=np.float32)
        n = len(arr)
        buffer[:-n] = buffer[n:]
        buffer[-n:] = arr
        samples_seen += n
        since_last_infer += n
        baseline_just_finished = False

        with state_lock:
            state.eeg_new.extend(arr[:, :N_EEG].tolist())
            state.status.samples_seen = samples_seen
            state.status.battery = float(arr[-1, 14])

        # Stream cleaned EEG paired with each raw chunk so the EEG tab can
        # overlay smoothly. Cleaning the full window per chunk costs a few ms.
        # We ship only the trailing `n` samples so cadence matches the raw stream.
        eeg_clean_cache: np.ndarray | None = None
        window_for_infer: np.ndarray | None = None
        if samples_seen >= win_samples:
            window_for_infer = buffer[-win_samples:]
            eeg_clean_cache = clean_window(
                window_for_infer[:, :N_EEG].T,
                window_for_infer[:, 8:14].T,
                cleaning_pipeline,
                fs=FS,
            )
            with state_lock:
                state.eeg_clean_new.extend(eeg_clean_cache[:, -n:].T.tolist())

        # ---- MI calibration tick (runs every LSL pull, not just every infer) ----
        do_fit = False
        fit_payload: tuple[np.ndarray, np.ndarray, np.ndarray, list[str]] | None = None
        if samples_seen >= win_samples:
            with state_lock:
                cal_mi = state.mi_cal
                if cal_mi.active:
                    now = time.time()
                    rem = cal_mi.internal.phase_dur - (now - cal_mi.internal.phase_start)
                    cal_mi.phase_remaining_s = max(0.0, rem)
                    if rem <= 0.0:
                        phase = cal_mi.phase
                        if phase == "cue":
                            cal_mi.phase = "record"
                            cal_mi.internal.phase_start = now
                            cal_mi.internal.phase_dur = mi_cal_record_dur
                        elif phase == "record":
                            # End of record: capture BOTH the fully-cleaned and the
                            # HP-only versions so we can fit two classifiers and compare.
                            win = buffer[-win_samples:]
                            eeg_t = win[:, :N_EEG].T.astype(np.float64)
                            imu_t = win[:, 8:14].T.astype(np.float64)
                            eeg_clean_t = clean_window(eeg_t, imu_t, cleaning_pipeline, fs=FS)
                            eeg_raw_t = hp_filter(eeg_t, fs=FS)
                            cal_mi.internal.trials_X_clean.append(eeg_clean_t.copy())
                            cal_mi.internal.trials_X_raw.append(eeg_raw_t.copy())
                            cal_mi.internal.trials_y.append(int(cal_mi.internal.seq[cal_mi.trial_idx]))
                            cal_mi.phase = "rest"
                            cal_mi.internal.phase_start = now
                            cal_mi.internal.phase_dur = MI_CAL.rest_dur
                        elif phase == "rest":
                            cal_mi.trial_idx += 1
                            if cal_mi.trial_idx >= cal_mi.total_trials:
                                cal_mi.phase = "fitting"
                                cal_mi.internal.phase_dur = 0.0
                                cal_mi.phase_remaining_s = 0.0
                                if not cal_mi.internal.fit_started:
                                    cal_mi.internal.fit_started = True
                                    do_fit = True
                                    fit_payload = (
                                        np.stack(cal_mi.internal.trials_X_clean),
                                        np.stack(cal_mi.internal.trials_X_raw),
                                        np.asarray(cal_mi.internal.trials_y, dtype=np.int64),
                                        list(cal_mi.classes),
                                    )
                            else:
                                cal_mi.phase = "cue"
                                cal_mi.internal.phase_start = now
                                cal_mi.internal.phase_dur = MI_CAL.cue_dur
                                cal_mi.current_label = cal_mi.classes[
                                    cal_mi.internal.seq[cal_mi.trial_idx]
                                ]

        if do_fit and fit_payload is not None:
            _run_riemann_fit(*fit_payload)

        if samples_seen < win_samples or since_last_infer < infer_samples:
            continue
        since_last_infer = 0

        window = window_for_infer if window_for_infer is not None else buffer[-win_samples:]
        eeg_raw = window[:, :N_EEG].T

        try:
            if eeg_clean_cache is not None:
                eeg_clean = eeg_clean_cache
            else:
                imu_raw = window[:, 8:14].T
                eeg_clean = clean_window(eeg_raw, imu_raw, cleaning_pipeline, fs=FS)

            # Per-consumer input selection. Lazily compute the HP-only variant
            # so we only pay for it when something actually wants "raw".
            with state_lock:
                cog_input = state.cognitive_input
                ssvep_input = state.ssvep.input
                ssvep_win_s = state.ssvep.window_s
                ssvep_threshold = state.ssvep.threshold

            _eeg_raw_hp: np.ndarray | None = None
            def _hp_only() -> np.ndarray:
                nonlocal _eeg_raw_hp
                if _eeg_raw_hp is None:
                    _eeg_raw_hp = hp_filter(eeg_raw.astype(np.float64), fs=FS)
                return _eeg_raw_hp

            eeg_for_cog = eeg_clean if cog_input == "clean" else _hp_only()
            eeg_for_ssvep = eeg_clean if ssvep_input == "clean" else _hp_only()

            bp = bandpowers(eeg_for_cog, FS)
            cog = cognitive_metrics(eeg_for_cog, FS)

            ssvep_n = max(int(FS), min(int(ssvep_win_s * FS), win_samples))
            ssvep_freq, ssvep_corrs = ssvep_clf.predict(eeg_for_ssvep[:, -ssvep_n:])
            ssvep_max_corr = float(np.max(ssvep_corrs))
            ssvep_predicted: float | None = (
                float(ssvep_freq) if ssvep_max_corr >= ssvep_threshold else None
            )

            # MI inference: Riemann consumes 250 Hz EEG directly (cleaned or
            # HP-only, per the loaded pickle). Skipped if no model is fitted
            # yet — the worker still publishes bandpower + cognitive + SSVEP.
            model = model_holder.model
            if model is None:
                mi_class, mi_probs = None, None
            else:
                cur_cfg = PRESETS[model_holder.preset]
                eeg_for_riemann = _hp_only() if cur_cfg.get("input") == "raw" else eeg_clean
                mi_class, mi_probs = model.predict(eeg_for_riemann)
                mi_probs = np.asarray(mi_probs)
        except Exception as e:
            print(f"[pipeline] inference error: {e}")
            continue

        with state_lock:
            state.bandpower = {k: v.tolist() for k, v in bp.items()}
            state.cognitive = cog
            state.ssvep.latest = {
                "freqs": list(state.ssvep.freqs),
                "corrs": ssvep_corrs.tolist(),
                "predicted_freq": ssvep_predicted,
                "max_corr": ssvep_max_corr,
            }

            cur_preset = model_holder.preset
            if cur_preset != last_preset:
                ema_probs = None
                last_preset = cur_preset

            if model is None or mi_probs is None:
                # No MI classifier loaded yet (fresh install, calibration
                # not run, or weights deleted). Publish None so the WS
                # consumer can show "no MI" rather than stale predictions.
                state.mi.preset = cur_preset
                state.mi.latest = None
            else:
                if state.mi.smooth:
                    alpha = float(state.mi.ema_alpha)
                    if ema_probs is None or ema_probs.shape != mi_probs.shape:
                        ema_probs = mi_probs.copy()
                    else:
                        ema_probs = alpha * mi_probs + (1.0 - alpha) * ema_probs
                    display = ema_probs
                else:
                    # Drop EMA history so re-enabling smoothing starts fresh.
                    ema_probs = None
                    display = mi_probs

                top_idx = int(display.argmax())
                if len(display) >= 2:
                    top_two = np.partition(display, -2)[-2:]
                    margin = float(top_two.max() - top_two.min())
                else:
                    margin = 1.0
                gated = bool(state.mi.smooth and margin < float(state.mi.gate_margin))
                label = "—" if gated else model.classes[top_idx]

                state.mi.preset = cur_preset
                state.mi.latest = {
                    "class": label,
                    "probs": display.tolist(),
                    "preset": cur_preset,
                    "classes": list(model.classes),
                    "gated": gated,
                }

            # Baseline calibration: aggregate cognitive samples + cleaned EEG
            # strides; finalize both when the window elapses.
            cal = state.baseline_cal
            if cal.active:
                cal.samples.append(cog)
                # Only the most-recent stride is "new" — avoid duplicating the
                # overlap from the sliding window.
                cal.eeg_chunks.append(eeg_clean[:, -infer_samples:].copy())
                elapsed = time.time() - cal.started_at
                cal.remaining_s = max(0.0, cal.duration_s - elapsed)
                if elapsed >= cal.duration_s:
                    if cal.samples:
                        keys = list(cog.keys())
                        agg = {k: np.array([s[k] for s in cal.samples]) for k in keys}
                        state.baseline = {
                            "mean": {k: float(v.mean()) for k, v in agg.items()},
                            "std":  {k: float(v.std() + 1e-6) for k, v in agg.items()},
                        }
                        print(f"[pipeline] baseline set after {len(cal.samples)} samples")
                    if cal.eeg_chunks:
                        big_eeg = np.concatenate(cal.eeg_chunks, axis=1)
                        try:
                            cleaning_pipeline.fit(big_eeg.astype(np.float64))
                            state.asr_fitted = True
                            cleaning_pipeline.save(ASR_PATH)
                            print(f"[pipeline] ASR fitted on {big_eeg.shape[1]} samples + saved → {ASR_PATH}")
                        except Exception as e:
                            import traceback
                            print(f"[pipeline] ASR fit failed: {e}")
                            print(f"[pipeline]   big_eeg shape={big_eeg.shape} dtype={big_eeg.dtype}")
                            traceback.print_exc()
                    cal.active = False
                    cal.remaining_s = 0.0
                    cal.samples = []
                    cal.eeg_chunks = []
                    cal.started_at = None
                    baseline_just_finished = True

        if baseline_just_finished:
            # `persist()` takes `state_lock` itself — call it after the
            # block above exits so we don't recurse the lock.
            persist()
            baseline_just_finished = False


def _run_riemann_fit(
    X_clean: np.ndarray,
    X_raw: np.ndarray,
    y: np.ndarray,
    classes: list[str],
) -> None:
    """Fit the 'clean' and 'raw' Riemann variants in one shot and persist both.

    Errors per variant are isolated so one failed pickle doesn't tank the other.
    """
    from modules.riemann_mi import RiemannMI
    variants = [
        ("clean", X_clean, PRESETS["riemann_clean"]["weights"]),
        ("raw",   X_raw,   PRESETS["riemann_raw"]["weights"]),
    ]
    results: dict[str, dict] = {}
    errors: list[str] = []
    for name, X_v, path in variants:
        try:
            rmi = RiemannMI()
            res = rmi.fit(X_v, y, classes, fs=FS)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            rmi.save(path)
            results[name] = res
            print(f"[mi-cal] {name}: CV acc={res['cv_accuracy']:.3f}, "
                  f"per-class={[f'{a:.2f}' for a in res['per_class_accuracy']]}, "
                  f"saved → {path}")
        except Exception as e:
            errors.append(f"{name}: {e}")
            print(f"[mi-cal] {name} fit failed: {e}")
    with state_lock:
        cal = state.mi_cal
        cal.phase = "error" if (errors and not results) else "done"
        cal.active = False
        for name in ("clean", "raw"):
            if name in results:
                cal.fit_results[name] = results[name]
                cal.fitted[name] = True
        if errors:
            cal.error = "; ".join(errors)
        cal.internal.trials_X_clean = []
        cal.internal.trials_X_raw = []
        cal.internal.trials_y = []
    if results:
        persist()
