"""Step 9: errors of step 8 are confined to the first/last outputs.  Measure the stage-2 weights of the edge
outputs directly: y[k] = sum_m w[m] f[m], f = filtered buffer (model low-pass, known good in the interior).
Solve w by least squares over buffer indices o-80 .. o+80 (resp. around the end) from 400 random inputs.
NOTE f is band-limited so w is only determined up to out-of-band components; we therefore compare
candidates in the 'prediction' domain as well (step 10).  Here: just look."""
import numpy as np, sys
from common import praat_resample
from model import *
np.set_printoptions(linewidth=220, precision=5, suppress=True)
n, old, new, J = 200, 16000, 8000, 2046
NF, o = 4096, 1000
rng = np.random.default_rng(1)
F = []; Y = []
for t in range(400):
    x = rng.standard_normal(n); y, pos = praat_resample(x, old, new)
    F.append(lowpass_buffer(x, NF, o, J)); Y.append(y)
F = np.array(F); Y = np.array(Y)
for k in (0, 1, len(pos) - 1):
    print(f"output {k} at pos {pos[k]}")
    for name, lo, hi in (("segment only", o, o + n), ("buffer window", o - 80, o + n + 80)):
        A = F[:, lo:hi]; w, res, rk, sv = np.linalg.lstsq(A, Y[:, k], rcond=1e-10)
        r = np.abs(A @ w - Y[:, k]).max()
        print(f"   LS over {name}: max resid {r:.2e}, rank {rk}/{hi-lo}")
    Wseg = interp_matrix(pos, n)[k]; 
    print("   seg-model resid:", np.abs(F[:, o:o+n] @ Wseg - Y[:, k]).max())
    Wb = interp_matrix(pos + o, NF)[k]
    print("   buf-model resid:", np.abs(F @ Wb - Y[:, k]).max())
