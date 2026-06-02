"""Riemannian motor-imagery classifier (MDM on 8–30 Hz covariances).

Pipeline:
  cleaned EEG → bandpass 8–30 Hz → covariance (OAS shrinkage) → MDM
MDM = Minimum Distance to Mean in the Riemannian manifold of SPD matrices —
the de-facto robust baseline for low-channel motor imagery.
"""

from __future__ import annotations

import pickle
from typing import Sequence

import numpy as np
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import cross_val_score


class RiemannMI:
    BAND = (8.0, 30.0)
    BUTTER_ORDER = 4

    def __init__(self):
        self.mdm: MDM | None = None
        self.cov: Covariances | None = None
        self.classes: list[str] = []
        self.fs: float | None = None
        self._sos = None

    def _bandpass(self, X: np.ndarray) -> np.ndarray:
        return sosfiltfilt(self._sos, X, axis=-1)

    def fit(self, X: np.ndarray, y: np.ndarray, classes: Sequence[str], fs: float) -> float:
        """X: (n_trials, n_ch, n_samples); y: int labels indexing `classes`.
        Returns 5-fold CV accuracy."""
        self.fs = float(fs)
        self.classes = list(classes)
        self._sos = butter(self.BUTTER_ORDER, self.BAND, btype="band", fs=fs, output="sos")

        Xf = self._bandpass(np.asarray(X, dtype=np.float64))
        self.cov = Covariances(estimator="oas")
        covs = self.cov.fit_transform(Xf)

        self.mdm = MDM()
        self.mdm.fit(covs, y)

        # Cheap sanity number for the UI. n_splits=5 if every class has ≥5 trials.
        n_splits = min(5, int(np.min(np.bincount(y))))
        if n_splits >= 2:
            score = float(cross_val_score(MDM(), covs, y, cv=n_splits, n_jobs=1).mean())
        else:
            score = float("nan")
        return score

    def predict(self, x_window: np.ndarray) -> tuple[int, np.ndarray]:
        """x_window: (n_ch, n_samples) cleaned EEG at self.fs.
        Returns (pred_idx, probs)."""
        if self.mdm is None or self.cov is None:
            raise RuntimeError("RiemannMI is not fitted")
        xf = self._bandpass(np.asarray(x_window, dtype=np.float64))
        c = self.cov.transform(xf[None, :, :])
        proba = self.mdm.predict_proba(c)[0]
        return int(np.argmax(proba)), np.asarray(proba, dtype=np.float64)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {"mdm": self.mdm, "cov": self.cov, "classes": self.classes,
                 "fs": self.fs, "band": self.BAND},
                f,
            )

    @classmethod
    def load(cls, path: str) -> "RiemannMI":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls()
        m.mdm = d["mdm"]
        m.cov = d["cov"]
        m.classes = d["classes"]
        m.fs = d["fs"]
        m._sos = butter(cls.BUTTER_ORDER, d["band"], btype="band", fs=m.fs, output="sos")
        return m
