"""s64: ppw=2 (and 3): pair at (k-60, k+40) + third impulse 0.5 at b for every b; print positions (b-k) where
r_h jumps by more than 1e-5 between neighbouring b, with the values either side. Known segment boundaries:
start = k-hw.., start+L0, start+M-1, start+M-1+L0. Other jumps = mean-window edges (or the local-peak rule)."""
import numpy as np, sys
from common import *
sr = 16000; F = 75.0; ts = 0.0101; P = sr / F; i = 2; L0 = 100
for ppw in (2.0, 3.0):
    n = int(sr * (0.05 + (ppw + 1) / F)); hw = (ppw + 1) / 2 * P; M = 2 * int(ppw * P // 2) - 2
    def praat(y):
        h = call(mk(y, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw); v = h.values[0][i]
        return call(h, "Get time from frame number", i + 1), (1 / (1 + 10 ** (-v / 10)) if v > -199 else 0.0)
    t, _ = praat(np.zeros(n) + 1e-9); c = t * sr - 0.5; k = int(np.floor(c)); start = int(np.floor(c - hw))
    x0 = np.zeros(n); x0[k - 60] = 1; x0[k + 40] = 1
    bs = [b for b in range(start - 4, k + int(hw) + 5) if b not in (k - 60, k + 40)]
    vals = []
    for b in bs:
        x = x0.copy(); x[b] += 0.5; vals.append(praat(x)[1])
    vals = np.array(vals)
    print(f"ppw {ppw} c {c:.2f} k {k} start k{start-k:+d} M {M}; expected segment edges at b-k = {start-k}, {start+L0-k}, {start+M-1-k}, {start+M-1+L0-k}")
    j = 0
    while j < len(bs) - 1:
        if abs(vals[j + 1] - vals[j]) > 1e-5:
            # skip the ripple zones right next to the impulses
            if min(abs(bs[j] - (k - 60)), abs(bs[j] - (k + 40)), abs(bs[j] - (k - 160)), abs(bs[j] - (k + 140))) > 45:
                print(f"   jump between b-k = {bs[j]-k:+d} and {bs[j+1]-k:+d}: {vals[j]:.7f} -> {vals[j+1]:.7f}")
        j += 1
