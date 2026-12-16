"""Bisect the trigger tolerance around doubling, both sides, many old rates.  Detector as in s12 (n=37, prec 50)."""
import numpy as np
from common import *
rng = np.random.default_rng(9)
def special(old, new, n=37, prec=50):
    x = rng.standard_normal(n); y, pos, *_ = praat(x, old, new, prec)
    return np.max(np.abs(interp(x, pos, prec) - y)) > 1e-6
print("old | boundary on high side: last triggering new, (new/old-2), (new*dx-2), new-2old | same on the low side")
for old in [8000.0, 5500.0, 44100.0, 1.0, 0.01, 1e6, 12345.678, 3.0, 7919.0, 22050.0]:
    dx = parselmouth.Sound(np.zeros(4), old).dx
    row = []
    for sgn in (1, -1):
        lo, hi = 2*old, 2*old*(1 + sgn*1e-3)     # lo triggers, hi does not
        assert special(old, lo) and not special(old, hi)
        for _ in range(200):
            mid = 0.5*(lo+hi)
            if mid == lo or mid == hi: break
            if special(old, mid): lo = mid
            else: hi = mid
        row.append("last yes %.17g first no %.17g  r-2: yes %.6e no %.6e | new*dx-2: yes %.6e no %.6e" % (lo, hi, lo/old-2, hi/old-2, lo*dx-2, hi*dx-2))
    print(old, "\n   +", row[0], "\n   -", row[1])
print("\nInside the tolerance, is the output identical to exact doubling (values, length, x1, dx)?")
x = rng.standard_normal(1001)
y0, _, x10, dx0, *_ = praat(x, 8000, 16000, 50)
for new in (16000.000001, 16000.001, 16000.01, 15999.99, 16000.015):
    y, _, x1, dx, *_ = praat(x, 8000, new, 50)
    print("  new=%r len %d (exact: %d) max|dy| %.3e  x1*new=%.12f dx*new=%.15f  x1=%.12g dx=%.12g (exact x1=%.12g dx=%.12g)" % (new, len(y), len(y0), np.max(np.abs(y[:len(y0)]-y0[:len(y)])), x1*new, dx*new, x1, dx, x10, dx0))
print("\nOther ratios within the same relative distance 1e-7: triggers at ratio r*(1+1e-7)?")
for r in (1.5, 2.5, 3, 4, 8, 1.0000001):
    print("  r=%g:" % r, special(8000, 8000*r*(1+1e-7)), special(8000, 8000*r*(1-1e-7)) if r > 1.001 else "")
