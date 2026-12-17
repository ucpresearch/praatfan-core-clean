"""s69: ppw=2: pair (k-60,k+40) + third impulse 0.5 at b: Praat r_h minus model (zero-extended buffer, Nraw=M+1,
mean k+-floor(P)), as a function of b (step 8). Localizes which sample positions the model treats wrongly."""
import numpy as np, sys
from common import *
from s66_hnr_impulse_grid import model, means
sr = 16000; F = 75.0; ts = 0.0101; P = sr / F; i = 2; ppw = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
n = int(sr * (0.05 + (ppw + 1) / F)); M = 2 * int(ppw * P // 2) - 2; hw = (ppw + 1) / 2 * P
def praat(y):
    h = call(mk(y, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw); v = h.values[0][i]
    return call(h, "Get time from frame number", i + 1), (1 / (1 + 10 ** (-v / 10)) if v > -199 else 0.0)
t, _ = praat(np.zeros(n) + 1e-9); k = int(np.floor(t * sr - 0.5)); start = int(np.floor(t * sr - 0.5 - hw))
x0 = np.zeros(n); x0[k - 60] = 1; x0[k + 40] = 1
print(f"ppw {ppw} k {k} start k{start-k:+d} M {M}; base praat {praat(x0)[1]:.9f} model {model(x0, t, ppw, means['k+-floor(P)'], M + 1, 100):.9f}")
out = []
for b in range(start - 8, k + int(hw) + 9, 8):
    if b in (k - 60, k + 40): b += 1
    x = x0.copy(); x[b] += 0.5
    out.append(f"{b-k:+d}:{(praat(x)[1] - model(x, t, ppw, means['k+-floor(P)'], M + 1, 100))*1e6:+.1f}")
print("b-k : (praat - model)*1e6\n  " + " ".join(out))
