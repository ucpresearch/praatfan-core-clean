"""First look: general-model residual, output length, x1 for a few pairs."""
import numpy as np
from common import *
rng = np.random.default_rng(1)
print("old new n prec | nout x1*new dx*new pos[0] | max|gen-praat| | max|even out - x| ")
for old, new in [(8000,11000),(8000,24000),(8000,15999),(8000,16001),(8000,16000),(5500,11000),(8000,32000),(8000,12000)]:
    for n in (20, 21, 1000):
        for prec in (1, 2, 50):
            x = rng.standard_normal(n)
            y, pos, x1, dx, sx1, sdx = praat(x, old, new, prec)
            g = interp(x, pos, prec)
            ev = np.max(np.abs(y[::2][:n] - x[:len(y[::2])])) if new == 2*old else np.nan
            print(old, new, n, prec, "|", len(y), x1*new, dx*new, pos[0], "| %.2e | %.2e" % (np.max(np.abs(g - y)), ev))
