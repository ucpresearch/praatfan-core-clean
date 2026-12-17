"""s63: ppw = 2 impulse cases against the model, to debug with something analytical.
Pair (a0, a0+100) with both impulses in both segments; then one impulse amplitude changed; then a third impulse."""
import numpy as np
from common import *
from s59_hnr_extent import best_strength
sr = 16000; F = 75.0; ts = 0.0101; P = sr / F; ppw = 2.0; i = 2
n = int(sr * (0.05 + (ppw + 1) / F))
def praat(y):
    h = call(mk(y, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw); v = h.values[0][i]
    return call(h, "Get time from frame number", i + 1), (1 / (1 + 10 ** (-v / 10)) if v > -199 else 0.0)
t, _ = praat(np.zeros(n) + 1e-9); c = t * sr - 0.5; k = int(np.floor(c))
cases = {"pair 1,1 at k-60,k+40": {k - 60: 1.0, k + 40: 1.0}, "pair 1,0.5": {k - 60: 1.0, k + 40: 0.5}, "pair 1,1 at k-250,k-150": {k - 250: 1.0, k - 150: 1.0},
         "pair + third 0.5 at k-300": {k - 60: 1.0, k + 40: 1.0, k - 300: 0.5}, "pair + third at k+150": {k - 60: 1.0, k + 40: 1.0, k + 150: 0.5},
         "pair + third at k+250": {k - 60: 1.0, k + 40: 1.0, k + 250: 0.5}, "single k-60 + tiny noise": {k - 60: 1.0}}
for nm, d in cases.items():
    x = np.zeros(n)
    for b, v in d.items(): x[b] = v
    if "noise" in nm: x += 1e-3 * np.random.default_rng(0).standard_normal(n)
    r = praat(x)[1]
    print(f"{nm}: praat r_h {r:.9f} | model mean=P {best_strength(x, sr, F, t, ppw, 'P', int(P)+1, int(P)):.9f} | model mean=hw {best_strength(x, sr, F, t, ppw, 'hw', int(P)+1, int(P)):.9f}")
