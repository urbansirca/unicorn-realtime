"""EEG artifact cleanup: IMU regression (stateless) + subspace cleaner (calibrated).

Pipeline order per window:
    eeg_raw  -->  IMU regression  -->  subspace cleaner (if fitted)  -->  cleaned

IMU regression
--------------
Linear least-squares fit of each EEG channel onto accel+gyro, subtracting the
IMU-explained component. Stateless — runs every window. Catches gross head/body
motion that registers on both EEG and the IMU.

Subspace cleaner (ASR-style)
----------------------------
At calibration: compute the covariance of clean baseline EEG, take its
eigendecomposition. Each eigenvector is a *spatial component* of normal EEG,
and its eigenvalue is the component's baseline variance.

Per window: project EEG into that PC space, measure per-component RMS, and
attenuate any component whose RMS exceeds `cutoff * baseline_RMS` back down
to threshold. Components that explode (blinks, jaw clench, electrode pops)
shrink; components within baseline are passed through unchanged. Reconstruct.

This is a simplified ASR — it captures the spatial-subspace artifact-suppression
idea without the full sliding-window calibration. Cheaper, no external deps,
and works fine for 8-channel real-time use.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

# Cached HP filter SOS coefficients per sample rate. ASR requires HP-filtered
# input (signal mean ~0, no slow drift) per the asrpy prerequisites.
_HP_SOS_CACHE: dict[float, np.ndarray] = {}
_HP_CUTOFF_HZ = 0.5


def _hp_sos(fs: float) -> np.ndarray:
    sos = _HP_SOS_CACHE.get(fs)
    if sos is None:
        sos = butter(2, _HP_CUTOFF_HZ, btype="high", fs=fs, output="sos")
        _HP_SOS_CACHE[fs] = sos
    return sos


class IMURegressor:
    """Stateless: subtract the linear IMU-explained component from each EEG channel."""

    @staticmethod
    def transform(eeg: np.ndarray, imu: np.ndarray) -> np.ndarray:
        """eeg: (n_eeg, n_samples). imu: (n_imu, n_samples). Returns cleaned eeg."""
        e_mean = eeg.mean(axis=1, keepdims=True)
        r_mean = imu.mean(axis=1, keepdims=True)
        e0 = eeg - e_mean
        r0 = imu - r_mean
        W, *_ = np.linalg.lstsq(r0.T, e0.T, rcond=None)
        predicted = (r0.T @ W).T   # (n_eeg, n_samples)
        return (e0 - predicted) + e_mean


class SubspaceCleaner:
    """Subspace-based artifact attenuator (ASR-style, simplified).

    Real ASR processes the signal in short sub-windows so brief transients
    (blinks, jaw clench) — which barely move the RMS over a full 4 s window —
    show up as huge excess variance within their sub-window and get attenuated.
    """

    def __init__(self, sfreq: float = 250.0, cutoff: float = 3.0, sub_window_s: float = 0.5):
        self.sfreq = sfreq
        self.cutoff = cutoff
        self._sub_len = max(8, int(sub_window_s * sfreq))
        self.fitted = False
        self._V: np.ndarray | None = None      # (n_ch, n_ch) eigenvectors
        self._sigma: np.ndarray | None = None  # (n_ch,) sqrt eigenvalues = baseline RMS per PC

    def fit(self, eeg: np.ndarray) -> None:
        """eeg: (n_ch, n_samples) of clean baseline data."""
        X = eeg - eeg.mean(axis=1, keepdims=True)
        C = (X @ X.T) / X.shape[1]
        eigvals, V = np.linalg.eigh(C)         # ascending
        idx = np.argsort(-eigvals)
        self._V = V[:, idx]
        self._sigma = np.sqrt(np.maximum(eigvals[idx], 1e-12))
        self.fitted = True

    def transform(self, eeg: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return eeg
        mean = eeg.mean(axis=1, keepdims=True)
        X = eeg - mean
        n = X.shape[1]
        out = np.empty_like(X)
        # Walk non-overlapping sub-windows; each gets its own per-PC attenuation,
        # so brief transients in one sub-window get killed without affecting others.
        for start in range(0, n, self._sub_len):
            end = min(start + self._sub_len, n)
            seg = X[:, start:end]
            Y = self._V.T @ seg
            rms = np.sqrt((Y ** 2).mean(axis=1)) + 1e-12
            gain = np.minimum(1.0, self.cutoff * self._sigma / rms)
            Y *= gain[:, None]
            out[:, start:end] = self._V @ Y
        return out + mean

    def reset(self) -> None:
        self.fitted = False
        self._V = None
        self._sigma = None


def clean_window(
    eeg: np.ndarray,
    imu: np.ndarray,
    subspace: SubspaceCleaner | None,
    fs: float = 250.0,
) -> np.ndarray:
    """High-pass (0.5 Hz) → IMU regression → subspace cleaning (if fitted).

    The HP step satisfies the ASR prerequisite that input data has zero mean and
    no slow drift; it runs before IMU regression so motion estimates aren't
    contaminated by DC, and before the subspace cleaner so its eigendecomposition
    isn't dominated by drift energy.
    """
    eeg = sosfiltfilt(_hp_sos(fs), eeg, axis=-1)
    out = IMURegressor.transform(eeg, imu)
    if subspace is not None:
        out = subspace.transform(out)
    return out
