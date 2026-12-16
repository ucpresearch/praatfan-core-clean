"""Step 10: re-check the 'established' eq.22 rule on UPSAMPLING, per output, especially near the ends."""
import numpy as np
from common import *
np.set_printoptions(linewidth=220, precision=3)
for old, new, n in ((8000, 11000, 200), (8000, 16000, 200), (10000, 44100, 57), (11000, 48000, 200), (5000, 8000, 301)):
    x = np.random.default_rng(0).standard_normal(n)
    y, pos = praat_resample(x, old, new)
    m = interp22(x, pos)
    e = np.abs(m - y)
    print(f"{old}->{new} n={n} nout={len(y)} pos[:4]={pos[:4]} .. pos[-3:]={pos[-3:]}")
    print("   err first 8:", e[:8], " last 8:", e[-8:], " interior max:", np.nanmax(e[8:-8]))
