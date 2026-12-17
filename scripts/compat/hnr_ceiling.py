"""The highest pitch the harmonicity analyses consider, read from Praat
(docs/compat-findings.md, "Harmonicity ceiling, read from Praat").

To Harmonicity has no ceiling setting. White noise plus one copy of
itself delayed by L samples has a correlation peak at lag L and none at
its multiples, so the harmonicity is high only if lag L is searched. For
equal levels the peak is r = 0.5, that is 0 dB; plain noise is far lower.
Sweeping L shows the shortest lag that is searched, hence the ceiling.

    python scripts/compat/hnr_ceiling.py
"""
import numpy as np
import parselmouth
from parselmouth.praat import call


def main():
    for sr in (16000.0, 44100.0):
        rng = np.random.default_rng(int(sr))
        n = int(2 * sr)
        base = rng.standard_normal(n + 400)
        lags = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 27, 30, 40, 60, 73, 74, 80, 120]
        for method, ppw in (("ac", 4.5), ("cc", 1.0)):
            plain = call(parselmouth.Sound(0.1 * base[:n], sr), f"To Harmonicity ({method})", 0.01, 75, 0.1, ppw).values[0]
            print(f"rate {sr:g}, To Harmonicity ({method}): plain noise median {np.median(plain):6.2f} dB")
            found = []
            for lag in lags:
                x = 0.1 * (base[400:400 + n] + base[400 - lag:400 - lag + n])
                v = call(parselmouth.Sound(x, sr), f"To Harmonicity ({method})", 0.01, 75, 0.1, ppw).values[0]
                med = float(np.median(v))
                found.append((lag, med))
                print(f"   echo at lag {lag:3d} ({sr / lag:8.1f} Hz): median {med:6.2f} dB")
            seen = [lag for lag, med in found if med > -3.0]
            print(f"   shortest lag that is searched: {min(seen)} samples ({sr / min(seen):.0f} Hz; Nyquist is {sr / 2:.0f} Hz)")


if __name__ == "__main__":
    main()
