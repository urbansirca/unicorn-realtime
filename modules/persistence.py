"""On-disk persistence of backend settings + calibration metadata.

The backend already pickles classifier weights to `weights/*.{pkl,pt}` as
a side-effect of training. This module handles the "glue" state that
those pickles don't capture:

  - User settings (MI smoothing, SSVEP threshold/window, selected preset)
  - Baseline calibration result (cognitive z-score mean/std)
  - Calibration metadata (CV accuracies, target recall, fitted flags)

The ASR cleaning state has its own pickle (`weights/asr_state.pkl`,
written by `PreprocessPipeline.save`) — see `modules/clean_pipeline.py`.

Storage format
--------------
A single JSON file (`weights/state.json`) versioned by `STATE_VERSION`.
On a version mismatch the file is ignored and the backend starts fresh —
no migration code. Writes are atomic (tmp + rename).

When to call
------------
- `persist()` after any transition that changes saved state — end of
  baseline cal, end of MI cal, end of P300 cal, settings POST endpoints.
- `restore()` once at startup, from `app_state.py`.
- `clear()` from `/calibrate/reset` (deletes the JSON + ASR pickle).

All three are best-effort: failures are logged and swallowed. Persistence
must never crash the worker thread.
"""
from __future__ import annotations

import json
import os
from typing import Any


STATE_PATH = "weights/state.json"
ASR_PATH = "weights/asr_state.pkl"
STATE_VERSION = 1


def persist() -> None:
    """Snapshot the currently-saved-worthy fields of `state` into
    `state.json`. Safe to call from any thread; never raises."""
    # Local imports break the circular dep (persistence → app_state → ...).
    from app_state import state, state_lock, model_holder
    try:
        with state_lock:
            payload = {
                "version": STATE_VERSION,
                "settings": {
                    "mi_preset": model_holder.preset,
                    "mi_smooth": state.mi.smooth,
                    "mi_ema_alpha": state.mi.ema_alpha,
                    "mi_gate_margin": state.mi.gate_margin,
                    "ssvep_window_s": state.ssvep.window_s,
                    "ssvep_threshold": state.ssvep.threshold,
                    "ssvep_freqs": list(state.ssvep.freqs),
                },
                "baseline": state.baseline,
                "asr_fitted": state.asr_fitted,
                "mi_cal": {
                    "fitted": dict(state.mi_cal.fitted),
                    "fit_results": _jsonify(state.mi_cal.fit_results),
                    "classes": list(state.mi_cal.classes),
                },
                "p300_cal": {
                    "fitted": state.p300_cal.fitted,
                    "cv_accuracy": state.p300_cal.cv_accuracy,
                    "target_recall": state.p300_cal.target_recall,
                    "n_target": state.p300_cal.n_target,
                    "n_nontarget": state.p300_cal.n_nontarget,
                },
            }
        os.makedirs(os.path.dirname(STATE_PATH) or ".", exist_ok=True)
        tmp = STATE_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, STATE_PATH)
    except Exception as e:
        print(f"[persist] save failed: {e}")


def restore() -> dict[str, Any]:
    """Read state.json. Returns {} if missing, corrupt, or version
    mismatched. Callers apply the values; this just reads."""
    if not os.path.exists(STATE_PATH):
        return {}
    try:
        with open(STATE_PATH) as f:
            data = json.load(f)
        if data.get("version") != STATE_VERSION:
            print(f"[persist] state.json version mismatch "
                  f"(got {data.get('version')}, expected {STATE_VERSION}); "
                  f"ignoring")
            return {}
        return data
    except Exception as e:
        print(f"[persist] load failed: {e}; ignoring")
        return {}


def clear() -> None:
    """Delete persisted state files. Called by `/calibrate/reset`."""
    for path in (STATE_PATH, ASR_PATH):
        try:
            if os.path.exists(path):
                os.remove(path)
                print(f"[persist] removed {path}")
        except Exception as e:
            print(f"[persist] could not delete {path}: {e}")


def _jsonify(obj: Any) -> Any:
    """Convert numpy types in fit_results dicts to plain Python so
    `json.dump` doesn't choke. fit_results is shallow (one level of dict
    of dicts of scalars/lists), so a recursive pass is fine."""
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(obj.tolist):
        try:
            return obj.tolist()
        except Exception:
            pass
    return obj
