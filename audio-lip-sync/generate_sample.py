import numpy as np
from scipy.io.wavfile import write


rate = 16000
duration = 2.5
t = np.linspace(0, duration, int(rate * duration), endpoint=False)

signal = (
    0.6 * np.sin(2 * np.pi * 180 * t) *
    (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
)

signal = np.int16(signal / np.max(np.abs(signal)) * 32767)

write("sample.wav", rate, signal)
