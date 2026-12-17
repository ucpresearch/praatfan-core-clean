"""s55: like s54 but prints r_h(b) - r_h(no third impulse) on a coarse grid of b, ppw = 1, 1.37, 2, 3."""
import numpy as np, sys
from common import *
sr = 16000; F = 75.0; ts = 0.0101; P = sr / F
for ppw in (1.0, 1.37, 2.0, 3.0):
    hw = (ppw + 1) / 2 * P; n = int(sr * (0.05 + (ppw + 1) / F)); i = 2; L0 = 100
    def rh(x):
        h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw); v = h.values[0][i]
        return call(h, "Get time from frame number", i + 1) * sr - 0.5, (0.0 if v <= -199 else 1 / (1 + 10 ** (-v / 10)))
    x0 = np.zeros(n); c, _ = rh(x0 + 1e-9)
    a0 = int(c) - 60; x0[a0] = 1; x0[a0 + L0] = 1; r0 = rh(x0)[1]
    out = []
    for frac in np.linspace(-1.02, 1.02, 52):
        b = int(round(c + frac * hw))
        if b in (a0, a0 + L0): b += 1
        x = x0.copy(); x[b] += 0.5
        out.append(f"{frac:+.2f}:{(rh(x)[1]-r0)*1e3:+.3f}")
    print(f"ppw {ppw} r0 {r0:.6f}; (b-c)/hw : 1000*(r - r0)\n   " + " ".join(out))
