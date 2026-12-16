"""How many zeros go before the signal in the resampler's low-pass FFT
(docs/compat-findings.md, "Resampler").

Resamples noise of several lengths and rates in compat mode with each
candidate padding and compares with Praat's "Resample" (precision 50).
Prints, per padding, how many sounds agree to 1e-10 and the worst
difference.

    python scripts/compat/resample_pad.py
"""
import numpy as np
import parselmouth
from parselmouth.praat import call

from praatfan.formant import _resample

PADS = [0, 1, 50, 100, 500, 900, 990, 998, 999, 1000, 1001, 1002, 1010, 1100, 2000, 5000]
RATES = [(16000.0, 11000.0), (44100.0, 10000.0), (22050.0, 11025.0),
         (48000.0, 11000.0), (8000.0, 5000.0)]
# lengths on both sides of the points where n + 2 * 1000 passes a power of two
LENGTHS = [700, 2095, 2097, 3000, 6192, 6193, 9000, 20001, 30767, 30769]


def main():
    worst = {p: 0.0 for p in PADS}
    exact = {p: 0 for p in PADS}
    total = 0
    for old, new in RATES:
        for n in LENGTHS:
            x = np.random.default_rng(n + int(old)).standard_normal(n) * 0.1
            ref = call(parselmouth.Sound(x, old), "Resample", new, 50).values[0]
            total += 1
            for p in PADS:
                y = _resample(x, old, new, 50, p, compat=True)
                if len(y) != len(ref):
                    raise SystemExit(f"length {len(y)} vs Praat {len(ref)} (n={n}, {old}->{new})")
                d = float(np.max(np.abs(y - ref)))
                worst[p] = max(worst[p], d)
                exact[p] += d < 1e-10
    print(f"{total} sounds; per padding: sounds within 1e-10 of Praat, worst max|diff|")
    for p in PADS:
        print(f"  pad {p:5d}: {exact[p]:3d}/{total}   worst {worst[p]:.1e}")


if __name__ == "__main__":
    main()
