"""s27: very_accurate: depth = min(Dmax, M - floor(lag) + k) (points available on the right), mirror on the left.
Scan Dmax and k. Then the same rule family for very_accurate off (Dmax 70) over ALL lags, to see which floor(lag)
misfit."""
import numpy as np, itertools
from common import *
from model import *
from s12_model_raw import lp_noise
sr = 16000; n = 5000
x = lp_noise(n, sr, 9000, 5)
for F in (50.0, 75.0, 20.0):
    P = sr / F; M = 2 * int(P // 2) - 2
    for va in (True, False):
        fa = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80, va=va))
        data = []
        for t, inten, cands in fa[2:-2]:
            r = raw_r(x, sr, F, t, Lmax=M)
            data += [(r, sr / f, s) for f, s in cands if f > 0]
        res = []
        for Dmax, k in itertools.product((70, 100, 200, 500, 700, 1000, 10 ** 6), (-1, 0, 1)):
            errs = np.array([abs(s - interp_fast(r, tau, max(1, min(Dmax, M - int(tau) + k)))) for r, tau, s in data])
            bad = sorted(set(int(tau) for (r, tau, s), e in zip(data, errs) if e > 1e-12))
            res.append((errs.max(), Dmax, k, len(bad), bad[:6], bad[-3:]))
        res.sort(key=lambda q: q[0])
        print(f"F {F} M {M} very_accurate={va} n={len(data)}")
        for q in res[:3]: print(f"    max|err| {q[0]:.1e} Dmax {q[1]} k {q[2]} misfit floor(lag) values: {q[3]} first {q[4]} last {q[5]}")
