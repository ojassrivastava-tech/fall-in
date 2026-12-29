"""A looping space hum: falling whoosh, deep hit on the way through, a slow swell as the light spreads."""

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io import wavfile


def make(path):
    SR, T = 48000, 12.0
    n = int(SR * T)
    t = np.arange(2 * n) / SR
    g = np.random.default_rng(4)
    out = np.zeros((2 * n, 2))
    near = lambda c, a, b: np.where(
        (t % T) < c, np.exp(-((((t % T) - c) / a) ** 2)), np.exp(-((((t % T) - c) / b) ** 2))
    )
    for f, a in (
        (55, 0.30),
        (82.5, 0.20),
        (110, 0.16),
        (164.8, 0.09),
        (220, 0.07),
        (277.2, 0.045),
        (329.6, 0.045),
    ):
        f = round(f * T) / T
        for c in (0, 1):
            out[:, c] += (
                a
                * np.sin(2 * np.pi * f * t + c * 0.8 + 0.8 * np.sin(2 * np.pi * t / T * 2 + f))
                * (0.65 + 0.35 * np.sin(2 * np.pi * t / T * 3 + f * 2 + c))
                * (1 + 0.9 * near(8.6, 3.2, 2.6) * (f > 100))
            )
    for c in (0, 1):
        w = g.normal(0, 1, 2 * n)
        out[:, c] += (
            sosfilt(butter(2, [180, 900], "band", fs=SR, output="sos"), w) * near(2.35, 0.95, 0.28) * 0.95
            + sosfilt(butter(2, [1500, 5200], "band", fs=SR, output="sos"), w) * near(2.38, 0.5, 0.16) * 0.30
        )
    x = np.clip((t % T) - 2.42, 0, None)
    out += (
        ((t % T) >= 2.42)
        * 0.95
        * np.exp(-x * 1.7)
        * np.sin(2 * np.pi * (38 * x + 2.2 * (1 - np.exp(-x * 12))))
        * np.clip(x * 200, 0, 1)
    )[:, None]
    for k in range(46):
        s = T + (4.2 + 7 * g.random())
        f = g.choice([880, 1108.7, 1318.5, 1760, 2217.5, 2637])
        x = np.clip(t - s, 0, None)
        p = g.uniform(0.2, 0.8)
        v = (t >= s) * 0.030 * np.exp(-x * 2.6) * np.sin(2 * np.pi * f * x) * np.clip(x * 200, 0, 1)
        tail = np.zeros(2 * n)
        tail[n:] = v[n:]
        out += np.c_[tail * (1 - p), tail * p]
    out = out[n:]
    out = np.tanh(out * 0.9)
    out *= 0.85 / np.abs(out).max()
    wavfile.write(path, SR, np.int16(out * 32767))


if __name__ == "__main__":
    make("sound.wav")
