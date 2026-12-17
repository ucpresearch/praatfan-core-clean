"""Step 2: full response matrix at ratio 2 (rows = observed output positions, cols = impulse position).
Tests: shift invariance (function of i-p only?), additive f(i-p)+g(i+p) structure, dependence on Precision."""
import numpy as np, sys
from common import *
np.set_printoptions(linewidth=220, precision=7)
def matrix(n, old=16000, new=8000, prec=50):
    cols = []
    for p in range(n):
        x = np.zeros(n); x[p] = 1
        y, pos = praat_resample(x, old, new, prec)
        cols.append(y)
    return np.array(cols).T, np.round(pos).astype(int)   # M[row, p]
if __name__ == "__main__":
    for n in (101, 103, 257):
        M, rows = matrix(n)
        np.save(f"M_{n}.npy", M); np.save(f"rows_{n}.npy", rows)
        print(f"n={n} rows {rows[0]}..{rows[-1]} step {rows[1]-rows[0]}  shape {M.shape}")
        # shift invariance: group by d = i-p
        d = rows[:, None] - np.arange(n)[None, :]
        s = rows[:, None] + np.arange(n)[None, :]
        worst = 0
        for dv in np.unique(d):
            v = M[d == dv]; worst = max(worst, v.max() - v.min())
        print("   max spread within a diagonal (0 if shift-invariant):", worst)
        # least squares fit M = f(d) + g(s)
        du, di = np.unique(d, return_inverse=True); su, si = np.unique(s, return_inverse=True)
        A = np.zeros((M.size, len(du) + len(su)))
        A[np.arange(M.size), di.ravel()] = 1; A[np.arange(M.size), len(du) + si.ravel()] = 1
        c, *_ = np.linalg.lstsq(A, M.ravel(), rcond=None)
        res = M.ravel() - A @ c
        print("   residual of f(i-p)+g(i+p) fit:", np.abs(res).max())
        g = c[len(du):]; f = c[:len(du)]
        print("   g(s) head:", g[:8]); print("   g(s) tail:", g[-8:])
        print("   f(d) center:", f[len(f)//2-4:len(f)//2+5])
        # precision dependence
        for prec in (2, 10, 50, 200):
            x = np.zeros(n); x[n//3] = 1
            y, _ = praat_resample(x, 16000, 8000, prec)
            print(f"   prec={prec}: max|diff vs prec 50| = {np.abs(y - M[:, n//3]).max():.3e}")
