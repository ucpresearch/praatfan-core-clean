"""Step 1: ratio 2, odd n: output = low-pass stage sampled at input samples (to be checked).
Print impulse responses at several positions/lengths; check positions are integers."""
import numpy as np
from common import *
np.set_printoptions(linewidth=200, precision=6, suppress=False)
for n in (101, 257, 1001):
    for p in (n//2, 10, 0, n-1):
        x = np.zeros(n); x[p] = 1
        y, pos = praat_resample(x, 16000, 8000)
        frac = np.abs(pos - np.round(pos)).max()
        print(f"n={n} imp@{p}: nout={len(y)} pos0={pos[0]:.6f} dpos={pos[1]-pos[0]:.6f} maxfrac={frac:.2e} sum={y.sum():.12f} max={np.abs(y).max():.6f}")
        k = int(np.argmin(np.abs(pos - p)))
        lo = max(0, k-6); print("   around impulse:", y[lo:k+7])
        print("   first 5:", y[:5], " last 5:", y[-5:])
