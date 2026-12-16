"""Step 3: hypothesis from step 2: M[i,p] = f(i-p) + g(i+p), with a +-0.5 centre and period-4 ripple,
looks like a periodic (DFT) brick wall plus ONE real basis function at the edge.
D(d) = M[i,p] - M[i+2,p-2] = f(d) - f(d+4) is free of g.  Family:
  f(d) = (1/N) [1 + 2 sum_{k=1}^{K-1} cos(2 pi k d/N) + c cos(2 pi K d/N)],  c in {0,1,2}
Sweep EVERY integer N in [n, NMAX], EVERY K in [1, N/2], c in {0,1,2}."""
import numpy as np, sys
from common import *
NMAX = 20000
def measure_D(n, old=16000, new=8000):
    p = n // 2 + 3
    x = np.zeros(n); x[p] = 1; y1, pos = praat_resample(x, old, new); rows = np.round(pos).astype(int)
    x = np.zeros(n); x[p - 2] = 1; y2, _ = praat_resample(x, old, new)
    D = y1[:-1] - y2[1:]; d = rows[:-1] - p       # f(d)-f(d+4)... (i+2)-(p-2)=d+4
    return d, D
def sweep(n, top=6):
    d, D = measure_D(n)
    sel = np.argsort(np.abs(d))[:24]            # 24 lags nearest zero (they carry most signal)
    sel = np.concatenate([sel, np.arange(0, len(d), max(1, len(d)//16))]); sel = np.unique(sel)
    dd = d[sel].astype(float); DD = D[sel]
    best = []
    for N in range(n, NMAX + 1):
        k = np.arange(1, N // 2 + 1)[:, None]
        c0 = np.cos(2 * np.pi * k * dd[None, :] / N); c4 = np.cos(2 * np.pi * k * (dd[None, :] + 4) / N)
        t = c0 - c4                                # term for bin k (the constant 1 cancels)
        cs = np.cumsum(t, axis=0)                  # sum_{k=1}^{j}
        full_before = np.vstack([np.zeros((1, len(dd))), cs[:-1]])   # sum_{k<K}
        for c in (0, 1, 2):
            model = (2 * full_before + c * t) / N
            err = np.abs(model - DD[None, :]).max(axis=1)
            j = np.argsort(err)[:3]
            for jj in j: best.append((err[jj], N, int(k[jj, 0]), c))
        if len(best) > 5000: best = sorted(best)[:50]
    best = sorted(best)[:top]
    # rescore the finalists on all lags
    print(f"n={n}: top candidates (err on subset, N, K, c):")
    for e, N, K, c in best:
        kk = np.arange(1, K)[:, None]; dv = d.astype(float)
        f = lambda z: (1 + 2 * np.cos(2*np.pi*kk*z[None,:]/N).sum(0) + c*np.cos(2*np.pi*K*z/N)) / N
        ef = np.abs(f(dv) - f(dv + 4) - D).max()
        print(f"   err_subset={e:.3e} err_all={ef:.3e}  N={N} K={K} c={c}  K/N={K/N:.6f}")
if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or (101, 103, 257):
        sweep(n)
