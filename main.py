from pylsl import StreamInlet, resolve_byprop
from time import time
import numpy as np
import torch

from modules.ku_mi_neurorvq import predict, load_model
from modules.bandpower import cognitive_metrics
from modules.preprocess import preprocess, FS, N_EEG

print("Looking for Unicorn LSL stream...")
streams = resolve_byprop("type", "EEG", timeout=10)
if not streams:
    raise RuntimeError("No EEG stream found - is unicorn2lsl.py running?")

inlet = StreamInlet(streams[0])
info = inlet.info()
print(
    f"Connected: {info.name()} @ {info.nominal_srate()} Hz, {info.channel_count()} channels"
)


BUFFER_SEC = 5
WINDOW_SEC = 4
WIN_SAMPLES = WINDOW_SEC * FS          # 1000 samples @ 250 Hz -> 800 @ 200 Hz
STRIDE_SAMPLES = int(1.0 * FS)         # infer every 1.0 s (250 new samples)

n_ch = info.channel_count()
buffer = np.zeros((BUFFER_SEC * FS, n_ch))

neuroRVQ = load_model()  # or load_model("high_gamma")

samples_seen = 0
since_last = 0
while True:
    chunk, ts = inlet.pull_chunk(timeout=0.1, max_samples=250)
    if not chunk:
        continue
    chunk = np.asarray(chunk)
    n = len(chunk)
    buffer[:-n] = buffer[n:]
    buffer[-n:] = chunk
    samples_seen += n
    since_last += n

    # wait until the buffer holds a full real window, then process on a stride
    if samples_seen < WIN_SAMPLES or since_last < STRIDE_SAMPLES:
        # print(f"buffering... {samples_seen}/{WIN_SAMPLES} samples seen, "
        #       f"{since_last}/{STRIDE_SAMPLES} since last window")
        continue
    since_last = 0

    # PSD-based metrics on the raw window (250 Hz, before model preprocessing)
    metrics = cognitive_metrics(buffer[-WIN_SAMPLES:][:, :N_EEG].T, FS)
    print("   " + "  ".join(f"{k}={v:.2f}" for k, v in metrics.items()))

    x = preprocess(buffer[-WIN_SAMPLES:])
    # print(f"window ready: {x.shape} @ {FS_MODEL} Hz  (mean {x.mean():+.2f}, std {x.std():.2f})")

    prediction, probs = predict(neuroRVQ, x)
    print(f"MI: {neuroRVQ.classes[prediction]:10s} probs {probs}")
