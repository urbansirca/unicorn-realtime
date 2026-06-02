import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from pylsl import StreamInlet, resolve_byprop

WINDOW_SEC = 5
FSAMPLE = 250
N_EEG = 8
CHANNEL_NAMES = ['Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'Oz', 'PO8']
BUFFER_LEN = WINDOW_SEC * FSAMPLE

print("Looking for Unicorn LSL stream...")
streams = resolve_byprop("type", "EEG", timeout=10)
if not streams:
    raise RuntimeError("No EEG stream found - is unicorn2lsl.py running?")
inlet = StreamInlet(streams[0])
print(f"Connected: {inlet.info().name()}")

buffer = np.zeros((N_EEG, BUFFER_LEN))
t_axis = np.linspace(-WINDOW_SEC, 0, BUFFER_LEN)

pg.setConfigOptions(antialias=False, background='k', foreground='w')
app = QtWidgets.QApplication([])
win = pg.GraphicsLayoutWidget(title="Unicorn EEG (live)")
win.resize(1100, 800)
win.show()

curves = []
plots = []
colors = [(255, 90, 90), (255, 165, 0), (255, 230, 0), (120, 220, 90),
          (80, 200, 220), (100, 140, 255), (180, 120, 240), (240, 120, 200)]

for i, name in enumerate(CHANNEL_NAMES):
    p = win.addPlot(row=i, col=0)
    p.setLabel('left', name, units='uV')
    p.showGrid(x=True, y=True, alpha=0.2)
    p.setXRange(-WINDOW_SEC, 0, padding=0)
    if i < N_EEG - 1:
        p.hideAxis('bottom')
    else:
        p.setLabel('bottom', 'time', units='s')
    if i > 0:
        p.setXLink(plots[0])
    curve = p.plot(pen=pg.mkPen(color=colors[i], width=1))
    plots.append(p)
    curves.append(curve)


def update():
    samples, _ = inlet.pull_chunk(timeout=0.0, max_samples=128)
    if not samples:
        return
    new = np.array(samples).T[:N_EEG]
    n = new.shape[1]
    if n >= BUFFER_LEN:
        buffer[:] = new[:, -BUFFER_LEN:]
    else:
        buffer[:, :-n] = buffer[:, n:]
        buffer[:, -n:] = new
    for i in range(N_EEG):
        y = buffer[i] - buffer[i].mean()
        curves[i].setData(t_axis, y)


timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(33)

app.exec()
