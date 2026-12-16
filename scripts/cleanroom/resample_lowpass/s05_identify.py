"""Step 5: per-n identification at ratio 2 (odd n) from 4 impulses, closed-form Dirichlet model.
  f(d;N,K,c) = (1/N)[ sin((2K-1) pi d/N)/sin(pi d/N) + c cos(2 pi K d/N) ]
  D(d) = f(d)-f(d+4) measured for odd AND even d (removes the K+-2 tie of step 3).
Mode 'all':  every integer N in [n, NMAX], every K in [1,N/2], c in {0,1,2}.
Mode 'pow2': every power of two N from 2 to 2^22 with N>=n (justified only by the 'all' runs), same K, c.
Then offset/basis: every o in [0,N), cos or sin (as step 4) using the 4 impulse columns.
usage: s05_identify.py all|pow2 NMAX n1 n2 ..."""
import numpy as np, sys
from common import *
def measure(n, old=16000, new=8000):
    p0 = n // 2 + 3
    cols = {}
    for p in (p0, p0 - 2, p0 + 1, p0 - 1):
        x = np.zeros(n); x[p] = 1; y, pos = praat_resample(x, old, new); cols[p] = y
    rows = np.round(pos).astype(int)
    d = np.concatenate([rows[:-1] - p0, rows[:-1] - (p0 + 1)])
    D = np.concatenate([cols[p0][:-1] - cols[p0 - 2][1:], cols[p0 + 1][:-1] - cols[p0 - 1][1:]])
    return rows, cols, d, D
def fmodel(d, N, K, c):
    d = np.asarray(d, float); s = np.sin(np.pi * d / N)
    with np.errstate(divide="ignore", invalid="ignore"):
        dirich = np.where(np.abs(s) < 1e-300, 2 * K - 1.0, np.sin((2 * K - 1) * np.pi * d / N) / s)
    return (dirich + c * np.cos(2 * np.pi * K * d / N)) / N
def identify(n, mode="pow2", NMAX=20000, verbose=True):
    rows, cols, d, D = measure(n)
    order = np.argsort(np.abs(d) + 0.1 * (d < 0))
    sel = np.unique(np.concatenate([order[:8], order[:: max(1, len(order) // 6)]]))
    dd = d[sel].astype(float); DD = D[sel]
    Ns = range(n, NMAX + 1) if mode == "all" else [2 ** e for e in range(1, 23) if 2 ** e >= n]
    best = []
    for N in Ns:
        K = np.arange(1, N // 2 + 1, dtype=float)[:, None]
        def F(z):
            s = np.sin(np.pi * z / N)[None, :]
            return np.sin((2 * K - 1) * np.pi * z[None, :] / N) / s, np.cos(2 * np.pi * K * z[None, :] / N)
        ok = (np.abs(np.sin(np.pi * dd / N)) > 1e-9) & (np.abs(np.sin(np.pi * (dd + 4) / N)) > 1e-9)
        a0, b0 = F(dd[ok]); a4, b4 = F(dd[ok] + 4)
        for c in (0, 1, 2):
            err = np.abs(((a0 - a4) + c * (b0 - b4)) / N - DD[ok][None, :]).max(axis=1)
            for j in np.argsort(err)[:3]: best.append((err[j], N, int(K[j, 0]), c))
        if len(best) > 3000: best = sorted(best)[:30]
    best = sorted(best)[:30]
    fin = sorted((np.abs(fmodel(d, N, K, c) - fmodel(d + 4, N, K, c) - D).max(), N, K, c) for _, N, K, c in best)
    e0, N, K, c = fin[0]
    if verbose:
        print(f"n={n} [{mode}] best: err={e0:.2e} N={N} K={K} c={c} | runner-up: err={fin[1][0]:.2e} N={fin[1][1]} K={fin[1][2]} c={fin[1][3]}", flush=True)
    # offset / basis
    th = 2 * np.pi * K / N
    ps = np.array(sorted(cols)); Mc = np.stack([cols[p] for p in ps], 1)
    rsel = np.unique(np.linspace(0, len(rows) - 1, 48).astype(int))   # <=48 rows spread over the whole output (memory)
    rows_all = rows; rows = rows[rsel]; Mc = Mc[rsel]
    R = Mc - fmodel(rows[:, None] - ps[None, :], N, K, 0)
    res = []
    for name, phi in (("cos", 0.0), ("sin", -np.pi / 2)):
        for o0 in range(0, N, 8192):
            o = np.arange(o0, min(N, o0 + 8192))[:, None]
            bi = np.cos(th * (rows[None, :] + o) + phi)            # chunk x rows
            bp = np.cos(th * (ps[None, :] + o) + phi)              # chunk x 4
            e = np.abs(R[None, :, :] - 2 / N * bi[:, :, None] * bp[:, None, :]).max(axis=(1, 2))
            res += [(e[j], name, o0 + j) for j in range(len(e))]
    res.sort()
    tied = [(r[1], r[2]) for r in res if r[0] < 1e-12]
    nt = next((r[0] for r in res if r[0] >= 1e-12), np.nan)
    if verbose:
        print(f"      offset: best err={res[0][0]:.2e}; tied(<1e-12): {tied[:8]}{'...' if len(tied)>8 else ''} ; best non-tied err={nt:.2e}", flush=True)
    return dict(n=n, N=N, K=K, c=c, err=e0, runner=fin[1], tied=tied, off_err=res[0][0], off_next=nt)
if __name__ == "__main__":
    mode = sys.argv[1]; NMAX = int(sys.argv[2])
    for n in map(int, sys.argv[3:]): identify(n, mode, NMAX)
