"""Shared helpers: call Praat, and the GENERAL (established) upsampling model."""
import numpy as np, parselmouth
from parselmouth.praat import call

def praat(x, old, new, prec=50):
    s = parselmouth.Sound(np.asarray(x, float), float(old))
    r = call(s, "Resample", float(new), int(prec))
    y = r.values[0].copy()
    pos = ((r.x1 + np.arange(len(y)) * r.dx - s.x1) / s.dx + 1.0) - 1.0
    return y, pos, r.x1, r.dx, s.x1, s.dx

def interp(x, pos, prec):
    """General model given in the task statement (vectorized by grouping on depth)."""
    x = np.asarray(x, float); n = len(x)
    pos = np.asarray(pos, float)
    out = np.empty(len(pos))
    lo = pos <= 0; hi = pos >= n - 1
    out[lo] = x[0]; out[hi] = x[n - 1]
    mid = ~(lo | hi)
    i0 = np.floor(pos).astype(np.int64); p = pos - i0
    ex = mid & (p == 0); out[ex] = x[i0[ex]]
    todo = mid & (p != 0)
    d = np.minimum(np.minimum(prec, i0 + 1), n - 1 - i0)
    for dv in np.unique(d[todo]):
        m = todo & (d == dv); ii = i0[m]; pp = p[m]
        if dv == 1:
            out[m] = (1 - pp) * x[ii] + pp * x[ii + 1]
        elif dv == 2:
            a, b, c, e = x[ii - 1], x[ii], x[ii + 1], x[ii + 2]
            out[m] = b + 0.5 * pp * (c - a + pp * (2 * a - 5 * b + 4 * c - e + pp * (3 * (b - c) + e - a)))
        else:
            offs = np.arange(-dv + 1, dv + 1)
            idx = ii[:, None] + offs[None, :]
            t = pp[:, None] - offs[None, :]
            den = np.where(offs[None, :] <= 0, pp[:, None] + dv, (1 - pp[:, None]) + dv)
            w = np.sinc(t) * (0.5 + 0.5 * np.cos(np.pi * np.abs(t) / den))
            out[m] = (w * x[idx]).sum(1)
    return out
