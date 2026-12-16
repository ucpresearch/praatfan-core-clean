"""Is the non-shift-invariant part a function of (i+2j)?  Fit A[i,j] = f(i-2j) + g(i+2j) by least squares."""
import numpy as np
from common import *
import scipy.sparse as sp, scipy.sparse.linalg as spl
def M(n, old=8000):
    return np.array([praat(np.eye(n)[j], old, 2*old, 50)[0] for j in range(n)]).T
for n in (12, 48, 49, 80):
    A = M(n)
    I, J = np.meshgrid(np.arange(2*n), np.arange(n), indexing="ij")
    a = (I - 2*J).ravel() + 2*n; b = (I + 2*J).ravel()
    na, nb = a.max()+1, b.max()+1
    R = np.arange(A.size)
    for name, cols, nc in (("f(i-2j) only", [a], na), ("f(i-2j)+g(i+2j)", [a, b+na], na+nb)):
        X = sp.csr_matrix((np.ones(len(R)*len(cols)), (np.tile(R, len(cols)), np.concatenate(cols))), shape=(A.size, nc))
        sol = spl.lsqr(X, A.ravel(), atol=1e-15, btol=1e-15, iter_lim=20000)[0]
        print(n, name, "max resid %.3e" % np.max(np.abs(X @ sol - A.ravel())))
    g = sol[na:]
    print("   g(s) for s=i+2j, first 24 (x1e6):", np.round(g[:24]*1e6, 1))
    print("   g last 12 (x1e6):", np.round(g[-12:]*1e6, 1))
    np.save("g_%d.npy" % n, g); np.save("f_%d.npy" % n, sol[:na])
