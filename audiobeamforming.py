import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt

DEVICE = 4      # set to the CA7's index or name from sd.query_devices()
CHANNELS = 2
SAMPLE_RATE = 48000
FREQ = 440.0
DURATION = 20.0     # seconds
AMPLITUDE = 0.2    # keep low, 6 speakers at once gets loud

# AMPLITUDE = [0.2, 0.2, 1.5, 1.5, 1.5]
# AMPLITUDE = [0.2, 0.2, 0.2, 0.2, 0.2]
AMPLITUDE = np.array([2, 2, 2, 2, 2])
# AMPLITUDE = [1, 0, 0, 0, 0]
FREQS = np.array([440, 440, 440, 440, 440], dtype=np.float64)

theta_deg = 90
theta = np.deg2rad(theta_deg)

d = 0.38
v = 343
l = v/440

t = np.arange(int(SAMPLE_RATE * DURATION)) / SAMPLE_RATE
els = np.arange(0, 5)

s = lambda theta, d, els: np.exp(2j * np.pi * els[:, None] * np.cos(theta) * d/l).reshape(-1,1) # Steering vector lambda

w = np.conj(s(theta, d, els)) # Steering vector

print(w)

z = AMPLITUDE[:, None] * np.exp(2j * np.pi * FREQS[:, None] * t[None, :]) # Complex Signal

data = np.real(z * w).T.astype(np.float32)

print(data.shape)

GAINS_DB = np.array([-20, -20, 0, 0, 0], dtype=np.float32)  # adjust to match which are loud
gains = 10 ** (GAINS_DB / 20)    # -10 dB -> ~0.316

data = data * gains

out = np.insert(data, 2, 0.0, axis=1)     # (N, 6), zeros at channel index 2
out = out.astype(np.float32)

sd.play(out, samplerate=SAMPLE_RATE, device=3)
sd.wait()