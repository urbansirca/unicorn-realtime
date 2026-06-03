"""4-button P300 oddball classifier.

The P300 is a positive ERP that peaks ~300 ms after an attended stimulus,
maximal over centro-parietal midline (Cz/Pz). In a 4-button oddball, all
four buttons flash one at a time in random order; only the flash of the
button the user is *attending to* evokes a P300. So a binary "target vs
non-target" classifier per flash, summed per target across many flashes,
is enough to decode which button was attended.

The classifier is shrinkage-LDA on bandpassed + baseline-corrected +
downsampled epochs. Shrinkage LDA is the standard for P300 BCIs — it
handles the high-feature-count / low-trial-count regime better than vanilla
LDA, and beats fancier classifiers in most P300 benchmarks.

Public surface:
    extract_epoch     — retro-slice an (N_EEG, n_samples) window from a
                        timestamped ring buffer at a given stim time
    preprocess_epoch  — pick channels + bandpass + baseline + downsample
                        + flatten into a 1-D feature vector
    P300LDA           — fit / score / save / load
"""

from __future__ import annotations

import os
import pickle

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def extract_epoch(
    eeg_buf: np.ndarray,      # (buffer_n, n_ch_total)
    ts_buf: np.ndarray,       # (buffer_n,) LSL clock timestamps
    n_eeg: int,
    t_stim: float,
    pre_ms: float,
    post_ms: float,
    fs: float,
) -> np.ndarray | None:
    """Slice an (n_eeg, n_pre + n_post) epoch centered on `t_stim`.

    Returns None if either end falls outside the buffer (caller should
    skip the epoch — happens on the very first events while the buffer
    is still priming).
    """
    n_pre = int(round(pre_ms / 1000.0 * fs))
    n_post = int(round(post_ms / 1000.0 * fs))
    idx = int(np.searchsorted(ts_buf, t_stim))
    start = idx - n_pre
    end = idx + n_post
    if start < 0 or end > eeg_buf.shape[0]:
        return None
    return eeg_buf[start:end, :n_eeg].T.astype(np.float64)


def preprocess_epoch(
    epoch: np.ndarray,            # (n_eeg, n_pre + n_post)
    fs: float,
    band: tuple[float, float],
    pre_ms: float,
    fs_target: int,
    channels: tuple[int, ...],
) -> np.ndarray:
    """Channel-pick → bandpass → baseline subtract → decimate → flatten.

    Returns a 1-D feature vector. Filter is applied across the full epoch
    (pre+post) so the bandpass edge effects sit in the pre segment, then
    we drop it during baseline subtraction.
    """
    x = epoch[list(channels), :]
    sos = butter(4, band, btype="band", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)

    n_pre = int(round(pre_ms / 1000.0 * fs))
    baseline = x[:, :n_pre].mean(axis=1, keepdims=True)
    x = x[:, n_pre:] - baseline

    decim = max(1, int(round(fs / fs_target)))
    x = x[:, ::decim]
    return x.flatten()


class P300LDA:
    """Shrinkage-LDA on flattened P300 epoch features.

    `decision_function` is the right scoring primitive for runtime: at
    selection time we sum it across all flashes per target (more positive
    = more "target-like"). Calibration fits with 5-fold CV to report
    held-out accuracy + target recall.
    """

    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None
        self.cv_accuracy: float | None = None
        self.target_recall: float | None = None
        self.confusion: list[list[int]] | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict:
        if X.shape[0] < 10 or len(np.unique(y)) < 2:
            raise ValueError(
                f"need ≥10 epochs and both classes — got {X.shape[0]} epochs, "
                f"labels={np.unique(y).tolist()}"
            )
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ])
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        y_pred = cross_val_predict(pipe, X, y, cv=kf)
        cm = confusion_matrix(y, y_pred, labels=[0, 1])
        acc = float((y_pred == y).mean())
        tp = int(cm[1, 1])
        fn = int(cm[1, 0])
        target_recall = float(tp / max(1, tp + fn))
        pipe.fit(X, y)
        self.pipeline = pipe
        self.cv_accuracy = acc
        self.target_recall = target_recall
        self.confusion = cm.tolist()
        return {
            "cv_accuracy": acc,
            "target_recall": target_recall,
            "confusion": cm.tolist(),
            "n_target": int((y == 1).sum()),
            "n_nontarget": int((y == 0).sum()),
        }

    def score(self, x: np.ndarray) -> float:
        if self.pipeline is None:
            raise RuntimeError("P300LDA not fitted")
        return float(self.pipeline.decision_function(x.reshape(1, -1))[0])

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "P300LDA":
        with open(path, "rb") as f:
            return pickle.load(f)
