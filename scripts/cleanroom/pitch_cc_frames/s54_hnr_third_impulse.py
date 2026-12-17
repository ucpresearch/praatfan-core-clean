"""s54: Harmonicity (cc) ppw=2: pair (a0, a0+100) + third impulse 0.5 at b; r_h as a function of b, runs of
(nearly) equal values. Shows the mean window and segment membership for a long window; a taper would show as
smoothly varying values instead of plateaus."""
import numpy as np, sys
from common import *
sr = 16000; F = 75.0; ts = 0.0101; P = sr / F; ppw = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
hw = (ppw + 1) / 2 * P; n = int(sr * (0.05 + (ppw + 1) / F)); i = 2; L0 = 100
def rh(x):
    h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw); v = h.values[0][i]
    return call(h, "Get time from frame number", i + 1) * sr - 0.5, (0.0 if v <= -199 else 1 / (1 + 10 ** (-v / 10)))
x0 = np.zeros(n); c, _ = rh(x0 + 1e-9)
a0 = int(c) - 60
x0[a0] = 1; x0[a0 + L0] = 1
print(f"ppw {ppw} c {c} hw {hw} frame [{c-hw:.2f},{c+hw:.2f}] pair at c{a0-c:+.1f}, c{a0+L0-c:+.1f}; no third impulse r = {rh(x0)[1]:.9f}")
runs = []
for b in range(int(c - hw) - 12, int(c + hw) + 12):
    if b in (a0, a0 + L0): continue
    x = x0.copy(); x[b] += 0.5
    r = rh(x)[1]
    if runs and abs(runs[-1][2] - r) < 2e-5: runs[-1][1] = b; runs[-1][3] = r
    else: runs.append([b, b, r, r])
big = [q for q in runs if q[1] - q[0] >= 3]
for q in big: print(f"   b-c {q[0]-c:+.1f} .. {q[1]-c:+.1f} (n={q[1]-q[0]+1}): r first {q[2]:.9f} last {q[3]:.9f}")
print("   (runs shorter than 3 samples omitted:", len(runs) - len(big), ")")
