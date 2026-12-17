"""s57: Harmonicity (cc): does adding a DC offset or a linear ramp to the sound change the values?
(ppw = 1: DC has no effect in Pitch cc.) If DC matters for ppw != 1, the subtracted mean is not a plain mean of
the samples that enter the correlation."""
import numpy as np
from common import *
sr = 16000; F = 75.0; rng = np.random.default_rng(5)
for ppw in (0.5, 1.0, 1.37, 2.0, 3.0, 4.5):
    n = int(sr * (0.08 + (ppw + 1) / F)); tt = np.arange(n) / sr
    x = sum(np.sin(2 * np.pi * h * 136.0 * tt + h) / h for h in range(1, 6)) * 0.1 + 0.03 * rng.standard_normal(n)
    def hv(y):
        return call(mk(y, sr), "To Harmonicity (cc)", 0.0101, F, 0.0, ppw).values[0].copy()
    r = lambda v: 1 / (1 + 10 ** (-v / 10))
    a = hv(x); b = hv(x + 0.3); c_ = hv(x + 0.3 * tt / tt[-1]); d = hv(2.5 * x)
    print(f"ppw {ppw}: max|dr| DC 0.3: {np.max(np.abs(r(a)-r(b))):.2e}; ramp 0..0.3: {np.max(np.abs(r(a)-r(c_))):.2e}; scale x2.5: {np.max(np.abs(r(a)-r(d))):.2e}")
