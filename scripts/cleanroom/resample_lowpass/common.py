"""Shared helpers: Praat call, and the (already established) eq.22 interpolator."""
import numpy as np
import parselmouth
from parselmouth.praat import call

def praat_resample(x, old, new, prec=50):
    s = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=old)
    r = call(s, "Resample", new, prec)
    return r.values[0].copy(), r.xs() * old - 0.5   # output, positions in input samples

def interp22(y, pos, N=50):
    """Boersma (1993) eq. 22 with depth N, vectorized over positions."""
    y = np.asarray(y, float); n = len(y)
    pos = np.asarray(pos, float)
    out = np.zeros(len(pos))
    i0 = np.floor(pos).astype(np.int64)
    phl = pos - i0
    for k, (x, l, p) in enumerate(zip(pos, i0, phl)):
        if x < 0 or x > n - 1:
            out[k] = np.nan; continue
        if p == 0.0:
            out[k] = y[l]; continue
        d = min(N, l + 1, n - 1 - l)
        if d < 1:
            out[k] = np.nan; continue
        il = np.arange(l - d + 1, l + 1); ir = np.arange(l + 1, l + d + 1)
        dl = x - il; dr = ir - x
        wl = np.sinc(dl) * (0.5 + 0.5 * np.cos(np.pi * dl / (p + d)))
        wr = np.sinc(dr) * (0.5 + 0.5 * np.cos(np.pi * dr / (1 - p + d)))
        out[k] = np.dot(wl, y[il]) + np.dot(wr, y[ir])
    return out
