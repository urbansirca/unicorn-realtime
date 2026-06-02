#!/usr/bin/env python
# Simulated Unicorn -> LSL stream for development without the hardware.
# Emits the same 16-channel layout as unicorn2lsl.py at 250 Hz.

import string
import random
import time
import numpy as np
from pylsl import StreamInfo, StreamOutlet

nchan = 16
fsample = 250
period = 1.0 / fsample

lsl_id = ''.join(random.choice(string.digits) for _ in range(6))
info = StreamInfo('Unicorn', 'EEG', nchan, fsample, 'float32', lsl_id)
outlet = StreamOutlet(info)
print(f'started simulated LSL stream: name=Unicorn, type=EEG, id={lsl_id}')

rng = np.random.default_rng()
counter = 0
battery = 100.0
next_t = time.perf_counter()

try:
    while True:
        dat = np.zeros(nchan, dtype=np.float32)

        # EEG: ~50 µV-scale pink-ish noise (white noise is fine for dev)
        dat[0:8] = rng.normal(0.0, 25.0, size=8)

        # Accelerometer: roughly stationary headset, ~1 g on z, small jitter
        dat[8] = rng.normal(0.0, 0.02)
        dat[9] = rng.normal(0.0, 0.02)
        dat[10] = rng.normal(1.0, 0.02)

        # Gyroscope: near zero deg/s with light jitter
        dat[11:14] = rng.normal(0.0, 0.5, size=3)

        # Battery: slow drain so it looks alive
        battery = max(0.0, battery - 1e-5)
        dat[14] = battery

        # Counter mirrors the real device's monotonic sample index
        dat[15] = counter

        outlet.push_sample(dat)

        if counter % fsample == 0:
            print(f'pushed {counter} samples, battery {battery:.1f}%')

        counter += 1

        # Pace to 250 Hz without drifting
        next_t += period
        sleep_for = next_t - time.perf_counter()
        if sleep_for > 0:
            time.sleep(sleep_for)
        else:
            # Fell behind; resync rather than spiral
            next_t = time.perf_counter()

except KeyboardInterrupt:
    print('\nstopping')
