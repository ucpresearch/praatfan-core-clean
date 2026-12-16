"""Model-free: thresholds in n where the transform length changes, by bisection on a kernel fingerprint
(impulse at sample 0, first 2 outputs; the fingerprint is bitwise constant within a regime).  Then, per regime,
which N (all powers of two 2^8..2^21, plus 3*2^k and 5*2^k as generic alternatives) reproduces Praat (o=1000,T=N-2,U=ceil(N/20))."""
import numpy as np, math
from common import *
from fwd import *
def fp(n):
    e = np.zeros(n); e[0] = 1
    return tuple(praat(e, 8000, 16000, 50)[0][:2])
grid = [1] + [2**k for k in range(1, 20)] + [600000]
fps = [fp(n) for n in grid]
th = []
for a, b, fa, fb in zip(grid[:-1], grid[1:], fps[:-1], fps[1:]):
    if fa == fb: continue
    lo, hi = a, b           # fp(lo)==fa, fp(hi)!=fa ; assumes one change per octave (checked below by the regime count)
    while hi - lo > 1:
        mid = (lo+hi)//2
        if fp(mid) == fa: lo = mid
        else: hi = mid
    th.append(hi)
print("first n of each new regime:", th)
print("  minus 2^k:", [(t, t - 2**int(round(math.log2(t)))) for t in th])
rng = np.random.default_rng(2)
cands = sorted(set([2**k for k in range(8, 22)] + [3*2**k for k in range(7, 20)] + [5*2**k for k in range(6, 19)]))
print("per regime: n at both ends -> best N among", len(cands), "candidates (score), runner-up")
for n in sorted(set([1, 2, 3] + [t-1 for t in th] + th + [600000])):
    x = rng.standard_normal(n); y = praat(x, 8000, 16000, 50)[0]
    res = sorted((np.max(np.abs(fwd(x, N, 1000, taper(N, N-2, math.ceil(N/20))) - y)), N) for N in cands if N >= n+1000 and N <= 8*(n+2000))
    print("  n=%7d nout=%8d  N=%8d %.2e | runner-up N=%d %.2e | N/(n+2000)=%.4f" % (n, len(y), res[0][1], res[0][0], res[1][1], res[1][0], res[0][1]/(n+2000)))
