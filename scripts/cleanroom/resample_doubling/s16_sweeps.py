"""Exhaustive one-parameter-family sweeps of the forward model (fwd.py), others held at their winners.
 A: N = every even integer in [n+1002, 4(n+2000)+8]   (o=1000, T=N-2, U=ceil(N/20))
 B: o = every integer 0..N-1 (circular placement), output read at 2o
 C: (T,U): T = N-12..N+12 step 0.5, U = every integer 1..N   (prefix-sum evaluation on 24 probe outputs; winners re-scored exactly)
 C2: non-integer U around the winner (step 0.01) incl. exactly N/20
 D: output start i0 = 2o-8..2o+8
 Score = max|model - Praat| on unit noise.  Prints winner and best non-winner."""
import numpy as np, sys, math
from common import *
from fwd import *
rng = np.random.default_rng(11)
def top(res, k=3): res = sorted(res, key=lambda t: t[0]); return res[:k]
def fmt(res): return "  ".join("%.2e@%s" % (r[0], r[1:]) for r in res)
for n in [int(a) for a in sys.argv[1:]]:
    x = rng.standard_normal(n); y = praat(x, 8000, 16000, 50)[0]
    U0 = lambda N: math.ceil(N/20)
    # A
    res = []
    for N in range(n+1002 + (n % 2), 4*(n+2000)+9, 2):
        res.append((np.max(np.abs(fwd(x, N, 1000, taper(N, N-2, U0(N))) - y)), N))
    tA = top(res); N = tA[0][1]
    print("n=%d\n A  N: range %d..%d (even)  -> %s" % (n, res[0][1], res[-1][1], fmt(tA)))
    g = taper(N, N-2, U0(N))
    # B
    res = []
    for o in range(N):
        buf = np.zeros(N); buf[(o+np.arange(n)) % N] = x
        res.append((np.max(np.abs(fwd(buf, N, 0, g, i0=2*o, nout=2*n) - y)), o))
    print(" B  o: range 0..%d -> %s" % (N-1, fmt(top(res))))
    # C  prefix sums over elements on probe outputs
    o = 1000; buf = np.zeros(N); buf[o:o+n] = x; X = np.fft.rfft(buf); K = N//2
    probe = np.unique(np.concatenate([np.arange(min(8, 2*n)), 2*n-1-np.arange(min(8, 2*n)), rng.integers(0, 2*n, 8)]))
    ii = 2*o + probe
    B = np.zeros((len(probe), N))
    B[:, 0] = X[0].real/N
    k = np.arange(1, K)
    B[:, 1:N-1:2] = (2/N)*X.real[None, 1:K]*np.cos(np.pi*np.outer(ii, k)/N)
    B[:, 2:N-1:2] = -(2/N)*X.imag[None, 1:K]*np.sin(np.pi*np.outer(ii, k)/N)
    B[:, N-1] = (2/N)*X[K].real*np.cos(np.pi*ii*K/N)
    e = np.arange(N)
    C0 = np.concatenate([np.zeros((len(probe), 1)), np.cumsum(B, 1)], 1)       # C0[:,m] = sum_{e<m}
    C1 = np.concatenate([np.zeros((len(probe), 1)), np.cumsum(B*e, 1)], 1)
    yp = y[probe]; res = []
    Us = np.arange(1, N+1).astype(float)
    for T in np.arange(N-12, N+12.01, 0.5):
        hi = min(N, int(math.ceil(T)))                     # elements e < T have gain > 0
        lo = np.clip(np.floor(T - Us).astype(int) + 1, 0, hi)   # elements e <= T-U have gain 1  -> ones for e < lo
        val = C0[:, lo] + (T*(C0[:, [hi]] - C0[:, lo]) - (C1[:, [hi]] - C1[:, lo]))/Us[None, :]
        sc = np.abs(val - yp[:, None]).max(0)
        for i in np.argsort(sc)[:3]: res.append((sc[i], T, Us[i]))
    tC = top(res, 5)
    print(" C  (T-N,U): T-N in -12..12 step .5, U in 1..%d  (probe score) -> %s" % (N, "  ".join("%.2e@(%.1f,%d)" % (s, T-N, U) for s, T, U in tC)))
    print("    exact re-score of top 3:", "  ".join("%.2e@(%.1f,%d)" % (np.max(np.abs(fwd(x, N, 1000, taper(N, T, U)) - y)), T-N, U) for s, T, U in tC[:3]),
          "  U_win/N = %.6f, N/20 = %.2f" % (tC[0][2]/N, N/20))
    Tw, Uw = tC[0][1], tC[0][2]
    res = [(np.max(np.abs(fwd(x, N, 1000, taper(N, Tw, U)) - y)), round(U, 2)) for U in list(np.arange(Uw-1, Uw+1.001, 0.01)) + [N/20]]
    print(" C2 U non-integer %g..%g step .01 and N/20 -> %s" % (Uw-1, Uw+1, fmt(top(res))))
    res = [(np.max(np.abs(fwd(x, N, 1000, taper(N, Tw, Uw), i0=i0) - y)), i0-2000) for i0 in range(1992, 2009)]
    print(" D  i0-2o in -8..8 -> %s" % fmt(top(res)))
