"""Shift invariance of the doubling response, and dependence of the kernel on n."""
import numpy as np
from common import *
def col(n, j, old=8000):
    e = np.zeros(n); e[j] = 1
    return praat(e, old, 2*old, 50)[0]
print("shift invariance: max |col_j[2j+m] - col_0[m]| over overlapping region")
for n in (7, 16, 33, 100, 257):
    c0 = col(n, 0); worst = 0
    for j in range(1, n):
        cj = col(n, j)
        worst = max(worst, np.max(np.abs(cj[2*j:] - c0[:2*n-2*j])))
    # symmetric?  col_{n-1}[2(n-1)-m] vs col_0[m]
    cl = col(n, n-1)
    print(n, "shift resid %.3e" % worst, " symmetry resid %.3e" % np.max(np.abs(cl[2*(n-1)::-1] - c0[:2*n-1])))
print("\nkernel h[0],h[1],h[2] (impulse at 0) vs n; '*' marks a change in h[0]")
prev = None
for n in range(2, 140):
    c0 = col(n, 0)
    s = "%4d  %.15f %.15f %.15f" % (n, c0[0], c0[1], c0[2] if len(c0) > 2 else np.nan)
    if prev is None or abs(c0[0]-prev) > 1e-13: s += "  *"
    prev = c0[0]; print(s)
