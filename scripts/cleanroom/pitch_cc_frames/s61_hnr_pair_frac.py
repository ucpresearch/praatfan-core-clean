"""s61: Harmonicity (cc) ppw=2 and 3, frames with fractional centres: for the pair (a, a+L0), L0 = 200 and 60,
first/last a seen (value > -200), relative to k = floor(c). Tests whether segment 1 start follows floor(c-hw)
or k - const, and the 'pair must reach c-P' limit seen in s52."""
import numpy as np
from common import *
sr = 16000; F = 75.0; ts = 0.0101; P = sr / F
for ppw in (2.0, 3.0, 1.37):
    hw = (ppw + 1) / 2 * P; n = int(sr * (0.07 + (ppw + 1) / F)); M = 2 * int(ppw * P // 2) - 2
    h0 = call(mk(np.zeros(n) + 1e-9, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw)
    for i in (1, 2, 3, 4):
        c = call(h0, "Get time from frame number", i + 1) * sr - 0.5; k = int(np.floor(c))
        out = []
        for L0 in (200, 60):
            def seen(a):
                x = np.zeros(n); x[a] = 1; x[a + L0] = 1
                return call(mk(x, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw).values[0][i] > -199
            lo_rng = range(int(c - hw) - 5, int(c - hw) + 6) if L0 == 200 else range(int(c - P) - L0 - 6, int(c - P) - L0 + 7)
            first = min(a for a in lo_rng if seen(a))
            e_guess = int(np.floor(c - hw)) + M - 1
            last = max(a for a in range(e_guess - 6, e_guess + 7) if seen(a))
            out.append(f"L0 {L0}: first a = k{first-k:+d} (first a+L0 = k{first+L0-k:+d}), last a = k{last-k:+d}")
        print(f"ppw {ppw} c {c:.2f} (floor(c-hw) = k{int(np.floor(c-hw))-k:+d}, hw {hw:.2f}, M {M}): " + " | ".join(out))
