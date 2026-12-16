"""Assume (to be tested by residual) a circular system with input period N: fit per-bin complex gains
   A[i,j] = (1/N) sum_k Re(a_k e^{i pi k (i-2j)/N}) + (1/N) sum_k Re(b_k e^{i pi k (i+2j)/N}),  k=0..N/2
   from a handful of impulse responses.  N and n from argv."""
import numpy as np, sys
from common import *
N = int(sys.argv[1]); n = int(sys.argv[2]); ncol = int(sys.argv[3]) if len(sys.argv) > 3 else 6
rng = np.random.default_rng(5)
cols = sorted(set([0, n-1] + list(rng.integers(0, n, ncol-2))))
k = np.arange(N//2 + 1)
rows = []; rhs = []
for j in cols:
    e = np.zeros(n); e[j] = 1; y = praat(e, 8000, 16000, 50)[0]
    i = np.arange(2*n)
    pf = np.pi*np.outer(i - 2*j, k)/N; pg = np.pi*np.outer(i + 2*j, k)/N
    rows.append(np.hstack([np.cos(pf), -np.sin(pf), np.cos(pg), -np.sin(pg)])/N); rhs.append(y)
X = np.vstack(rows); y = np.concatenate(rhs)
c, res, rank, sv = np.linalg.lstsq(X, y, rcond=1e-13)
print("N", N, "n", n, "cols", cols, "rank", rank, "of", X.shape, "max resid %.3e" % np.max(np.abs(X@c-y)))
K = len(k); a = c[:K] + 1j*c[K:2*K]; b = c[2*K:3*K] + 1j*c[3*K:]
np.save("ab_%d_%d.npy" % (N, n), np.stack([a, b]))
# held-out check
jt = int(rng.integers(0, n)); e = np.zeros(n); e[jt] = 1; yt = praat(e, 8000, 16000, 50)[0]; i = np.arange(2*n)
pred = (np.real(np.exp(1j*np.pi*np.outer(i-2*jt, k)/N) @ a) + np.real(np.exp(1j*np.pi*np.outer(i+2*jt, k)/N) @ b))/N
print("held-out column", jt, "max err %.3e" % np.max(np.abs(pred - yt)))
