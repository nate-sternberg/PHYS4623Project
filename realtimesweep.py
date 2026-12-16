import time
import numpy as np
import sounddevice as sd

SR = 48000
FREQ = 440.0
d = 0.38
l = 343 / FREQ
els = np.arange(5)

GAINS_DB = np.array([-20, -20, 0, 0, 0], dtype=np.float64)
amp = 1 * 10 ** (GAINS_DB / 20)          # per-channel amplitude, keep max < 1

SWEEP_MIN, SWEEP_MAX = 10.0, 170.0         # degrees from the array axis
SWEEP_PERIOD = 10.0                        # seconds for one there-and-back

frame_idx = 0                              # running sample counter

def theta_of_t(t):
    phase = (t / SWEEP_PERIOD) % 1.0
    tri = 1 - np.abs(2 * phase - 1)        # triangle wave, 0 -> 1 -> 0
    return np.deg2rad(SWEEP_MIN + (SWEEP_MAX - SWEEP_MIN) * tri)

def callback(outdata, frames, time_info, status):
    global frame_idx
    if status:
        print(status)
    t = (frame_idx + np.arange(frames)) / SR           # absolute time of each sample
    theta = theta_of_t(t)                              # (frames,) angle per sample

    # conj of your steering vector, evaluated per sample: (5, frames)
    w = np.exp(-2j * np.pi * els[:, None] * np.cos(theta)[None, :] * d / l)
    z = np.exp(2j * np.pi * FREQ * t)[None, :]         # carrier, phase continuous across blocks

    x = np.real(amp[:, None] * z * w).T                # (frames, 5)
    outdata[:, [0, 1, 3, 4, 5]] = x
    outdata[:, 2] = 0.0                                # the dummy channel
    frame_idx += frames

with sd.OutputStream(samplerate=SR, device=3, channels=6, dtype="float32",
                     callback=callback, blocksize=1024):
    time.sleep(30)                                     # play for 30 s