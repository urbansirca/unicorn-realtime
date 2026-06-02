#!/usr/bin/env python
# Streams Unicorn Hybrid Black EEG data to LSL.
# Based on unicorn2lsl by Robert Oostenveld (GPL-3.0), with gyro offsets fixed.

import serial
import struct
import string
import random
import numpy as np
from pylsl import StreamInfo, StreamOutlet
from dotenv import load_dotenv
import os

env = load_dotenv()

device = os.environ.get("SERIAL_DEVICE")
timeout = 5
nchan = 16
fsample = 250

start_acq = [0x61, 0x7C, 0x87]
stop_acq = [0x63, 0x5C, 0xC5]

s = serial.Serial(device, 115200, timeout=timeout)
print(f"connected to serial port {device}")

lsl_id = ''.join(random.choice(string.digits) for _ in range(6))
info = StreamInfo('Unicorn', 'EEG', nchan, fsample, 'float32', lsl_id)
outlet = StreamOutlet(info)
print(f'started LSL stream: name=Unicorn, type=EEG, id={lsl_id}')

s.write(start_acq)
if s.read(3) != b'\x00\x00\x00':
    raise RuntimeError("cannot start data stream")
print('started Unicorn')

try:
    while True:
        dat = np.zeros(nchan)
        payload = s.read(45)

        if payload[0:2] != b'\xC0\x00' or payload[43:45] != b'\x0D\x0A':
            raise RuntimeError("invalid packet")

        battery = 100 * float(payload[2] & 0x0F) / 15

        eeg = np.zeros(8)
        for ch in range(8):
            eegv = struct.unpack('>i', b'\x00' + payload[(3 + ch * 3):(6 + ch * 3)])[0]
            if eegv & 0x00800000:
                eegv = eegv | 0xFF000000
            eeg[ch] = float(eegv) * 4500000. / 50331642. # convert to microvolts

        accel = np.zeros(3)
        accel[0] = float(struct.unpack('<h', payload[27:29])[0]) / 4096.
        accel[1] = float(struct.unpack('<h', payload[29:31])[0]) / 4096.
        accel[2] = float(struct.unpack('<h', payload[31:33])[0]) / 4096.

        gyro = np.zeros(3)
        gyro[0] = float(struct.unpack('<h', payload[33:35])[0]) / 32.8
        gyro[1] = float(struct.unpack('<h', payload[35:37])[0]) / 32.8
        gyro[2] = float(struct.unpack('<h', payload[37:39])[0]) / 32.8

        counter = struct.unpack('<L', payload[39:43])[0]
        
        cue = 0 # TODO: implement cue/marker

        dat[0:8] = eeg
        dat[8:11] = accel
        dat[11:14] = gyro
        dat[14] = battery
        # dat[15] = cue
        dat[15] = counter

        outlet.push_sample(dat)

        if counter % fsample == 0:
            print(f'received {counter} samples, battery {battery:.0f}%')

except KeyboardInterrupt:
    print('\nstopping')
finally:
    s.write(stop_acq)
    s.close()
