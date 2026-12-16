"""Step 6: thresholds of N(n) by bisection on odd n at ratio 2 (identify() in pow2 mode sweeps every power of 2
>= n up to 2^22, every K, c, offset, basis).  Brackets are found by doubling, not guessed."""
import numpy as np
from s05_identify import identify
cache = {}
def info(n):
    if n not in cache: cache[n] = identify(n, "pow2", verbose=False)
    return cache[n]
# coarse scan by doubling to find brackets
ns = [9, 17, 33, 65, 129, 257, 513, 1025, 2049, 4097, 8193, 16385, 32769, 65537]
print("coarse scan:")
for n in ns:
    r = info(n); print(f"  n={n:6d} N={r['N']:7d} K={r['K']:6d} c={r['c']} err={r['err']:.1e} runner={r['runner'][0]:.1e} tied={sorted(r['tied'])[:4]} offerr={r['off_err']:.1e} next={r['off_next']:.1e}", flush=True)
print("bisection (odd n only):")
for a, b in zip(ns[:-1], ns[1:]):
    if info(a)["N"] == info(b)["N"]: continue
    lo, hi = a, b
    while hi - lo > 2:
        mid = (lo + hi) // 2; mid += (mid % 2 == 0)
        if mid >= hi: mid -= 2
        if info(mid)["N"] == info(lo)["N"]: lo = mid
        else: hi = mid
    print(f"  N={info(lo)['N']} up to n={lo};  N={info(hi)['N']} from n={hi}", flush=True)
print("all identified (n, N, K, c, tied offsets):")
for n in sorted(cache):
    r = cache[n]; print(f"  {n:6d} {r['N']:7d} {r['K']:6d} {r['c']} err={r['err']:.1e} {sorted(r['tied'])}")
