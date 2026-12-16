"""Structure of the deviation from shift invariance. A[i,j] vs i-2j."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=3, suppress=False)
def M(n, old=8000):
    return np.array([praat(np.eye(n)[j], old, 2*old, 50)[0] for j in range(n)]).T
for n in (12, 48):
    A = M(n)
    # collect values by lag
    lags = {}
    for i in range(2*n):
        for j in range(n):
            lags.setdefault(i-2*j, []).append((i, j, A[i, j]))
    print("n", n)
    for m in sorted(lags)[::max(1, len(lags)//24)]:
        v = np.array([a for _, _, a in lags[m]])
        print(" lag %4d count %3d mean % .6f spread %.2e   first few (i:val-mean):" % (m, len(v), v.mean(), np.ptp(v)),
              " ".join("%d:% .1e" % (i, a - v.mean()) for i, _, a in lags[m][:6]))
    # deviation matrix relative to median per lag
    D = np.zeros_like(A)
    for m, l in lags.items():
        med = np.median([a for _, _, a in l])
        for i, j, a in l: D[i, j] = a - med
    print(" |D| max per output row (x1e6):"); print(np.round(np.abs(D).max(1)*1e6, 1))
    print(" |D| max per input col (x1e6):"); print(np.round(np.abs(D).max(0)*1e6, 1))
    print(" rank of D (sv):", np.linalg.svd(D, compute_uv=False)[:6])
