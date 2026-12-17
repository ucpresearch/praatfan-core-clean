"""s52: Harmonicity (cc), ppw = 2 and 3: map of r_h = 1/(1+10^(-h/10)) for the impulse pair (a, a+L0) over a,
for several L0, printed as runs (a relative to c). r ~ 1/sqrt(n1*n2) tells how many impulses each segment holds."""
import numpy as np, sys
from common import *
sr = 16000; F = 75.0; ts = 0.0101; P = sr / F
for ppw in (2.0, 3.0):
    hw = (ppw + 1) / 2 * P; n = int(sr * (0.05 + (ppw + 1) / F)); i = 2
    for L0 in (20, 71, 150, 200):
        runs = []
        for a in range(0, n - L0):
            x = np.zeros(n); x[a] = 1; x[a + L0] = 1
            h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw)
            v = h.values[0][i]; r = 0.0 if v <= -199 else 1 / (1 + 10 ** (-v / 10))
            key = round(r, 2)
            if runs and runs[-1][2] == key: runs[-1][1] = a
            else: runs.append([a, a, key])
        c = call(h, "Get time from frame number", i + 1) * sr - 0.5
        print(f"ppw {ppw} L0 {L0} c {c:.2f} hw {hw:.2f} frame [{c-hw:.1f}, {c+hw:.1f}] runs (a-c from..to: r): " + "; ".join(f"{r[0]-c:.1f}..{r[1]-c:.1f}: {r[2]}" for r in runs if r[2] > 0))
