"""SSVEP detection via Canonical Correlation Analysis (CCA).

Zero-calibration: the reference signals are pure sinusoids at each target frequency
(plus harmonics). For a given EEG window, the target frequency whose references best
correlate with the EEG is the one the user is attending to.
"""

import numpy as np
from sklearn.cross_decomposition import CCA


def _reference(freq, n_samples, fs, n_harmonics):
    """Sin/cos reference bank for one frequency: (n_samples, 2*n_harmonics)."""
    t = np.arange(n_samples) / fs
    cols = []
    for h in range(1, n_harmonics + 1):
        cols.append(np.sin(2 * np.pi * h * freq * t))
        cols.append(np.cos(2 * np.pi * h * freq * t))
    return np.column_stack(cols)


class SSVEPClassifier:
    def __init__(self, freqs, fs, n_harmonics=3, channels=None):
        """
        freqs:       target stimulus frequencies (Hz)
        fs:          sample rate of windows passed to predict()
        n_harmonics: harmonics included in each reference (3 is typical)
        channels:    channel indices to use (default: all). For the Unicorn,
                     occipital/parietal [4, 5, 6, 7] (Pz, PO7, Oz, PO8) is a good pick.
        """
        self.freqs = list(freqs)
        self.fs = fs
        self.n_harmonics = n_harmonics
        self.channels = channels
        self._cca = CCA(n_components=1)
        self._ref_cache = {}   # n_samples -> [reference bank per freq]

    def _references(self, n_samples):
        if n_samples not in self._ref_cache:
            self._ref_cache[n_samples] = [
                _reference(f, n_samples, self.fs, self.n_harmonics) for f in self.freqs
            ]
        return self._ref_cache[n_samples]

    def correlations(self, window):
        """window: (n_channels, n_samples). Returns canonical correlation per freq."""
        X = np.asarray(window, dtype=float)
        if self.channels is not None:
            X = X[self.channels]
        X = X.T   # CCA expects (n_samples, n_features)
        corrs = []
        for Y in self._references(X.shape[0]):
            Xc, Yc = self._cca.fit_transform(X, Y)
            corrs.append(abs(np.corrcoef(Xc[:, 0], Yc[:, 0])[0, 1]))
        return np.array(corrs)

    def predict(self, window):
        """Returns (predicted_freq, correlations array)."""
        corrs = self.correlations(window)
        return self.freqs[int(np.argmax(corrs))], corrs


if __name__ == "__main__":
    # synthetic self-test: inject an SSVEP at `target` and check it is recovered
    fs, n = 250, 4 * 250
    t = np.arange(n) / fs
    freqs = [7.5, 8.57, 12.0, 15.0]
    target = 12.0
    rng = np.random.default_rng(0)
    eeg = rng.standard_normal((8, n))
    for ch in (5, 6, 7):  # occipital
        eeg[ch] += 1.5 * np.sin(2 * np.pi * target * t)
    clf = SSVEPClassifier(freqs, fs, channels=[4, 5, 6, 7])
    pred, corrs = clf.predict(eeg)
    print("freqs:", freqs)
    print("corrs:", np.round(corrs, 3))
    print(f"predicted {pred} Hz (true {target} Hz)")
