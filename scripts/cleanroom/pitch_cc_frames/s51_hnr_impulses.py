"""s51: Harmonicity (cc) with impulse pairs (a, a+L0), as s06/s11 did for Pitch: for the middle frame find
 s1,e1 = first/last a for which the pair gives a defined value (> -200) at lag L0 = round(P/3)  -> segment 1
 Lc    = largest L0 that gives a defined value with a = s1 + 2
Report relative to c, P and ppw."""
import numpy as np
from common import *
def val(x, sr, ts, F, ppw, i):
    h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw)
    return call(h, "Get time from frame number", i + 1), h.values[0][i]
sr = 16000
for F in (75.0, 93.0):
    for ppw in (1.0, 2.0, 3.0, 4.5, 1.37, 0.5, 0.25):
        for ts in (0.0101, 0.00737):
            P = sr / F; hw = (ppw + 1) / 2 * P
            n = int(sr * (0.05 + (ppw + 1) / F)); i = 2
            t, _ = val(np.zeros(n) + 1e-9, sr, ts, F, ppw, i); c = t * sr - 0.5
            L0 = int(P / 3)
            def seen(a, L=L0):
                x = np.zeros(n); x[a] = 1; x[a + L] = 1
                return val(x, sr, ts, F, ppw, i)[1] > -199
            A = [a for a in range(max(0, int(c - hw) - 8), int(c + hw) + 8 - L0) if seen(a)]
            s1, e1 = A[0], A[-1]
            Ls = [L for L in range(2, int(1.3 * P) + 4) if seen(s1 + 2, L)]
            print(f"F {F} ppw {ppw} ts {ts} P {P:.3f} hw {hw:.3f} c {c:.3f} | s1 {s1} (c-hw {c-hw:.3f}) e1 {e1} M {e1-s1+1} contiguous {len(A)==e1-s1+1} | ppw*P {ppw*P:.3f} | lags seen {Ls[0]}..{Ls[-1]} (count {len(Ls)})")
