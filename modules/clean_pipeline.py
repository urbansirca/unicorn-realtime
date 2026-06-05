"""Real-time EEG cleaning via meegkit (ZapLine + ASR) plus IMU regression.

Pipeline order per window:
    eeg_raw  ->  HP (0.5 Hz)  ->  ZapLine (50 Hz)  ->  IMU regression  ->  ASR  ->  cleaned

Stages
------
HP filter (scipy butterworth, 0.5 Hz, zero-phase)
    Removes DC and slow drift. Required by ASR (which assumes zero-mean,
    drift-free input) and by ZapLine (so line-noise estimation isn't biased
    by low-frequency energy).

ZapLine (meegkit.dss.dss_line)
    Removes 50 Hz line noise via DSS. Compared to an IIR notch this avoids
    ringing and phase distortion around the line frequency — important when
    downstream features include narrowband power near 50 Hz (e.g. high beta).
    Stateless: runs per window.

IMU regression (custom, stateless)
    Linear least-squares fit of each EEG channel onto accel+gyro, subtracts
    the IMU-explained component. Catches gross head/body motion that registers
    on both EEG and the IMU. Not a standard EEG step — kept because this rig
    exposes IMU channels alongside EEG.

ASR (meegkit.asr.ASR)
    Subspace artifact rejection. Calibrated once on a clean baseline; per
    window it attenuates principal components whose variance exceeds
    `cutoff` standard deviations of the baseline distribution. Until fitted,
    this stage is a no-op.

Downstream per-feature filtering (bandpass to a band of interest, downsampling
to a model's expected rate, CAR, etc.) lives in each consumer module — see
`modules/mi.preprocess_neurorvq` and `modules/riemann_mi.RiemannMI`.
"""

import contextlib
import io
import os
import pickle

import numpy as np
from scipy.signal import butter, sosfiltfilt

import meegkit.asr as _mk_asr
import meegkit.utils.asr as _mk_utils_asr
from meegkit.asr import ASR
from meegkit.dss import dss_line


# meegkit numpy-2.x compat shim
# -----------------------------
# meegkit.utils.asr.fit_eeg_distribution returns (mu, sigma, alpha, beta).
# On numpy >= 2, some intermediate result becomes a length-1 ndarray rather
# than a 0-d / native scalar, and the unpack inside asr_calibrate at
# `mu[ichan], sig[ichan], alpha, beta = fit_eeg_distribution(...)` raises
#   TypeError: only 0-dimensional arrays can be converted to Python scalars
# which numpy re-raises as
#   ValueError: setting an array element with a sequence.
# Coerce each return value to a Python scalar at the boundary. Drop this once
# meegkit upstream is numpy-2 clean.
def _scalarize(v):
    arr = np.asarray(v)
    return arr.item() if arr.size == 1 else v


_orig_fit_eeg_distribution = _mk_utils_asr.fit_eeg_distribution


def _patched_fit_eeg_distribution(*args, **kwargs):
    return tuple(_scalarize(v) for v in _orig_fit_eeg_distribution(*args, **kwargs))


_mk_utils_asr.fit_eeg_distribution = _patched_fit_eeg_distribution
# asr_calibrate in meegkit.asr may have imported the symbol at module load, so
# also patch the reference in that namespace if it's bound there.
if hasattr(_mk_asr, "fit_eeg_distribution"):
    _mk_asr.fit_eeg_distribution = _patched_fit_eeg_distribution


_HP_SOS_CACHE: dict[float, np.ndarray] = {}
_HP_CUTOFF_HZ = 0.5
LINE_FREQ_HZ = 50.0


def _hp_sos(fs: float) -> np.ndarray:
    sos = _HP_SOS_CACHE.get(fs)
    if sos is None:
        sos = butter(2, _HP_CUTOFF_HZ, btype="high", fs=fs, output="sos")
        _HP_SOS_CACHE[fs] = sos
    return sos


def hp_filter(eeg: np.ndarray, fs: float = 250.0) -> np.ndarray:
    """Zero-phase 0.5 Hz high-pass. eeg: (n_ch, n_samples)."""
    return sosfiltfilt(_hp_sos(fs), eeg, axis=-1)


def _imu_regress(eeg: np.ndarray, imu: np.ndarray) -> np.ndarray:
    """Subtract the linear IMU-explained component from each EEG channel.
    eeg: (n_eeg, n_samples). imu: (n_imu, n_samples)."""
    e_mean = eeg.mean(axis=1, keepdims=True)
    r_mean = imu.mean(axis=1, keepdims=True)
    e0 = eeg - e_mean
    r0 = imu - r_mean
    W, *_ = np.linalg.lstsq(r0.T, e0.T, rcond=None)
    predicted = (r0.T @ W).T
    return (e0 - predicted) + e_mean


def _zapline(eeg: np.ndarray, fs: float, fline: float, nfft: int) -> np.ndarray:
    """ZapLine line-noise removal. eeg in (n_ch, n_samples); meegkit wants
    (n_samples, n_channels), so we transpose at the boundary.

    `dss_line` unconditionally prints "Power of components removed by DSS: ..."
    every call — fine in a notebook, noisy at 10 Hz in a realtime loop. We
    swallow its stdout to keep the server log readable.
    """
    X = eeg.T
    nfft_eff = min(nfft, X.shape[0])
    with contextlib.redirect_stdout(io.StringIO()):
        cleaned, _ = dss_line(X, fline=fline, sfreq=fs, nremove=1, nfft=nfft_eff)
    return cleaned.T


class PreprocessPipeline:
    """Stateful EEG cleaning pipeline.

    Only ASR carries state; the rest of the pipeline is stateless and runs
    every window. Before `fit()` is called, ASR is a no-op and the pipeline
    still cleans via HP + ZapLine + IMU regression.
    """

    def __init__(
        self,
        fs: float = 250.0,
        asr_cutoff: float = 5.0,
        line_freq: float = LINE_FREQ_HZ,
        zapline_nfft: int = 512,
    ):
        self.fs = fs
        self.asr_cutoff = asr_cutoff
        self.line_freq = line_freq
        self.zapline_nfft = zapline_nfft
        self._asr = ASR(sfreq=fs, cutoff=asr_cutoff, method="euclid")
        self.fitted = False

    def fit(self, eeg: np.ndarray) -> None:
        """Calibrate ASR on a clean baseline. eeg: (n_ch, n_samples).

        The baseline is run through HP + ZapLine first so ASR's variance
        statistics live in the same domain as the per-window inputs.
        """
        x = hp_filter(eeg.astype(np.float64), self.fs)
        x = _zapline(x, self.fs, self.line_freq, self.zapline_nfft)
        self._asr.fit(x)
        self.fitted = True

    def transform(self, eeg: np.ndarray, imu: np.ndarray) -> np.ndarray:
        """Full pipeline on one window. eeg: (n_eeg, n_samples), imu: (n_imu, n_samples)."""
        x = hp_filter(eeg.astype(np.float64), self.fs)
        x = _zapline(x, self.fs, self.line_freq, self.zapline_nfft)
        x = _imu_regress(x, imu.astype(np.float64))
        if self.fitted:
            x = self._asr.transform(x)
        return x

    def reset(self) -> None:
        self._asr = ASR(sfreq=self.fs, cutoff=self.asr_cutoff, method="euclid")
        self.fitted = False

    def save(self, path: str) -> None:
        """Pickle the fitted ASR + params. No-op if not fitted (so callers
        can call unconditionally without checking)."""
        if not self.fitted:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({
                "fs": self.fs,
                "asr_cutoff": self.asr_cutoff,
                "line_freq": self.line_freq,
                "zapline_nfft": self.zapline_nfft,
                "asr": self._asr,
            }, f)
        os.replace(tmp, path)

    def restore(self, path: str) -> None:
        """Load ASR state from disk into this instance, replacing any
        prior fit. Mutates self so callers that hold a `cleaning_pipeline`
        reference see the change without re-importing.

        Raises ValueError if the saved fs doesn't match — using a wrong-
        rate ASR would silently destroy the signal."""
        with open(path, "rb") as f:
            d = pickle.load(f)
        if d.get("fs") != self.fs:
            raise ValueError(
                f"ASR state fs={d.get('fs')} ≠ pipeline fs={self.fs}"
            )
        self._asr = d["asr"]
        self.fitted = True


def clean_window(
    eeg: np.ndarray,
    imu: np.ndarray,
    pipeline: PreprocessPipeline | None,
    fs: float = 250.0,
) -> np.ndarray:
    """Functional wrapper around `PreprocessPipeline.transform`. If `pipeline`
    is None, falls back to HP only."""
    if pipeline is None:
        return hp_filter(eeg, fs)
    return pipeline.transform(eeg, imu)
