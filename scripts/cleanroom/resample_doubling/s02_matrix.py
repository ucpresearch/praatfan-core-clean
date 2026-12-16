"""Response matrix for the doubling case, small n. Linearity, precision dependence, shift structure."""
import numpy as np, sys
from common import *
np.set_printoptions(linewidth=250, precision=4, suppress=True)
def M(n, old, new, prec):
    cols = []
    for j in range(n):
        e = np.zeros(n); e[j] = 1
        cols.append(praat(e, old, new, prec)[0])
    return np.array(cols).T   # out x in
rng = np.random.default_rng(0)
for n in (5, 6, 8, 9):
    A = M(n, 8000, 16000, 50)
    print("n", n, "shape", A.shape); print(A)
    x = rng.standard_normal(n)
    print(" linearity resid", np.max(np.abs(A @ x - praat(x, 8000, 16000, 50)[0])))
    for prec in (1, 2, 10, 200):
        print(" prec", prec, "max diff of matrix vs prec 50:", np.max(np.abs(M(n, 8000, 16000, prec) - A)))
    print(" 5500 vs 8000:", np.max(np.abs(M(n, 5500, 11000, 50) - A)))
    print(" col sums", A.sum(0)); print(" row sums", A.sum(1))
    sv = np.linalg.svd(A, compute_uv=False); print(" singular values", sv)
