"""Step 11: measured stage-2 weights (upsampling = no filter; impulses give the weight matrix exactly).
Print the weights of the first outputs next to eq.22 with various depths."""
import numpy as np, sys
from common import *
np.set_printoptions(linewidth=220, precision=6, suppress=True)
def wmatrix(n, old, new, prec=50):
    cols = []
    for p in range(n):
        x = np.zeros(n); x[p] = 1; y, pos = praat_resample(x, old, new, prec); cols.append(y)
    return np.array(cols).T, pos
if __name__ == "__main__":
    old, new, n = [int(a) for a in sys.argv[1:4]] if len(sys.argv) > 3 else (8000, 11000, 120)
    W, pos = wmatrix(n, old, new)
    np.save(f"W_{old}_{new}_{n}.npy", W); np.save(f"Wpos_{old}_{new}_{n}.npy", pos)
    for k in list(range(6)) + [len(pos) - 3, len(pos) - 2, len(pos) - 1]:
        w = W[k]; nz = np.nonzero(np.abs(w) > 1e-15)[0]
        print(f"out {k} pos {pos[k]:.4f}: nonzero taps {nz.min() if len(nz) else None}..{nz.max() if len(nz) else None} (count {len(nz)}) sum={w.sum():.6f}")
        print("    ", w[nz][:8], "..." if len(nz) > 8 else "")
