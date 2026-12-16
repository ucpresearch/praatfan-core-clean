"""Sweep FFT length N (every integer) and cutoff bin K for the shift-invariant part f(m):
   f(m) ~ (1/N)[1 + 2 sum_{k=1}^{K-1} cos(pi k m/N)] + w*(2/N) cos(pi K m/N) + (period-4 nuisance, since f/g split is ambiguous there)
   w (edge-bin weight) and nuisance solved by least squares. Score = max |resid| over all lags."""
import numpy as np, sys
for n in (12, 48, 49, 80):
    f = np.load("f_%d.npy" % n); m = np.arange(len(f)) - 2*n
    keep = (m >= -2*n+2) & (m <= 2*n-1); f = f[keep]; m = m[keep].astype(float)
    nuis = np.stack([np.ones_like(m), np.cos(np.pi*m/2), np.sin(np.pi*m/2), np.cos(np.pi*m)], 1)
    Q, _ = np.linalg.qr(nuis); P = lambda v: v - Q @ (Q.T @ v)
    fp = P(f)
    res = []
    for N in range(4, 9001):
        K = np.arange(1, N+1)
        # base(K) = (1/N)(1+2 sum_{k=1}^{K-1} cos(pi k m/N)) = sin(pi (2K-1) m/(2N)) / (N sin(pi m/(2N)))
        den = N*np.sin(np.pi*m/(2*N)); safe = np.abs(den) > 1e-12
        base = np.where(safe[None, :], np.sin(np.pi*(2*K[:, None]-1)*m[None, :]/(2*N)) / np.where(safe, den, 1)[None, :], (2*K[:, None]-1)/N)
        edge = (2/N)*np.cos(np.pi*K[:, None]*m[None, :]/N)
        bp = base - (base @ Q) @ Q.T; ep = edge - (edge @ Q) @ Q.T
        r0 = fp[None, :] - bp
        ee = (ep*ep).sum(1); w = np.where(ee > 1e-20, (r0*ep).sum(1)/np.where(ee > 1e-20, ee, 1), 0)
        r = r0 - w[:, None]*ep
        sc = np.abs(r).max(1)
        for i in np.argsort(sc)[:2]: res.append((sc[i], N, K[i], w[i]))
    res.sort()
    print("n=%d  best (score, N, K, w):" % n)
    seenN = set()
    for s, N, K, w in res[:400]:
        if N in seenN: continue
        seenN.add(N); print("   %.3e  N=%d K=%d w=%.6f  K/N=%.6f" % (s, N, K, w, K/N))
        if len(seenN) >= 8: break
