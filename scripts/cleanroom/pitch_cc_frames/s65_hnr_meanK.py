"""s65: Harmonicity (cc): infer the mean-window length K from the analytic impulse-pair case (both impulses in
both segments, common mean m = 2/K):  r = (1-e)/(2-e), e = 8/K - 4M/K^2.  Pair at (k-30, k+30)."""
import numpy as np
from common import *
ts = 0.0101; i = 2
for sr, F in ((16000, 75.0), (16000, 93.0), (22050, 110.5), (8000, 77.0)):
    P = sr / F
    for ppw in (1.0, 1.2, 1.37, 1.5, 2.0, 2.5, 3.0, 4.5):
        n = int(sr * (0.05 + (ppw + 1) / F)); M = 2 * int(ppw * P // 2) - 2
        def praat(y):
            h = call(mk(y, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw); v = h.values[0][i]
            return call(h, "Get time from frame number", i + 1), (1 / (1 + 10 ** (-v / 10)) if v > -199 else 0.0)
        t, _ = praat(np.zeros(n) + 1e-9); c = t * sr - 0.5; k = int(np.floor(c))
        x = np.zeros(n); x[k - 30] = 1; x[k + 30] = 1
        r = praat(x)[1]; e = (1 - 2 * r) / (1 - r)
        disc = 64 - 16 * e * M
        Ks = [(8 + sg * np.sqrt(disc)) / (2 * e) for sg in (1, -1)] if disc >= 0 else [np.nan, np.nan]
        print(f"sr {sr} F {F} ppw {ppw}: P {P:.2f} hw {(ppw+1)/2*P:.2f} M {M} r {r:.9f} -> K = {Ks[0]:.2f} or {Ks[1]:.2f} (disc {disc:.3f}); K/P {Ks[0]/P:.3f} or {Ks[1]/P:.3f}")
