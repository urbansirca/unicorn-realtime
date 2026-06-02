"""EEG preprocessing for the NeuroRVQ model: notch + bandpass, downsample, CAR."""

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, iirnotch, tf2sos

FS = 250            # Unicorn native rate
FS_MODEL = 200      # rate the NeuroRVQ model expects
N_EEG = 8           # EEG = first 8 channels; rest are accel/gyro/etc.

# Unicorn's 8 EEG electrodes in hardware order (channels 0-7). The KU MI model
# expects PO9/PO10; we substitute our PO7/PO8 (adjacent parieto-occipital sites)
# into those slots positionally. Must match CHANNELS in modules/ku_mi_neurorvq.py.
ELECTRODES = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
assert len(ELECTRODES) == N_EEG

# Bandpass band MUST match the KU MI training preprocessing or predictions degrade.
# 0.5-45 Hz is broadband; MI often uses 8-30.
BAND = (0.5, 45.0)
LINE_FREQ = 50.0    # mains hum: 50 Hz in Europe, 60 Hz in the Americas
NOTCH_Q = 30.0      # higher Q = narrower notch

_bandpass = butter(4, BAND, btype="band", fs=FS, output="sos")
_notch = tf2sos(*iirnotch(LINE_FREQ, NOTCH_Q, fs=FS))
filter_params = np.vstack([_notch, _bandpass])   # notch + bandpass applied in one pass


def preprocess(window):
    """window: (n_samples, n_ch) @ 250 Hz -> (N_EEG, 800) @ 200 Hz, model-ready."""
    eeg = window[:, :N_EEG].T                          # (8, 1000)
    eeg = sosfiltfilt(filter_params, eeg, axis=-1)     # zero-phase notch+bandpass @ 250 Hz
    eeg = resample_poly(eeg, up=4, down=5, axis=-1)    # 250 -> 200 Hz, (8, 800)
    eeg = eeg - np.mean(eeg, axis=0, keepdims=True)    # CAR (common average reference)
    return np.ascontiguousarray(eeg, dtype=np.float32)
