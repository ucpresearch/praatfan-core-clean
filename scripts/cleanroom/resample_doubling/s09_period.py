"""Wrap-around / periodicity: impulse at 0 gives kernel at lags 0..2n-1; impulse at n-1 gives lags -(2n-2)..1.
If the system is circular with period P (in output samples), k0[m] == kl[m-P].  Scan every P."""
import numpy as np
from common import *
for n in (48, 2096, 2097, 3000):
    e = np.zeros(n); e[0] = 1; k0 = praat(e, 8000, 16000, 50)[0]       # lag m = index
    e = np.zeros(n); e[-1] = 1; kl = praat(e, 8000, 16000, 50)[0]      # lag m = index - 2(n-1)
    out = []
    for P in range(2*n + 2, 4*n - 2):   # need overlap: m in [P-(2n-2), 2n-1]
        m = np.arange(P - (2*n - 2), 2*n)
        if len(m) < 8: break
        d = np.max(np.abs(k0[m] - kl[m - P + 2*(n-1)]))
        out.append((d, P, len(m)))
    out.sort()
    print("n=%d best periods (maxdiff, P, overlap):" % n, ["%.2e P=%d ov=%d" % t for t in out[:4]])
