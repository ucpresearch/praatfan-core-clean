"""Step 8: step 7 fails for some cases (e.g. 16000->8000 with EVEN n).  Where does the provisional model differ?
Print positions and the error profile along the output."""
import numpy as np, sys
from common import praat_resample
from model import *
np.set_printoptions(linewidth=200, precision=3)
for (n, old, new, J) in ((200, 16000, 8000, 2046), (301, 16000, 11000, 2814), (200, 44100, 10000, 926), (200, 48000, 11000, 936)):
    x = np.random.default_rng(0).standard_normal(n)
    y, pos = praat_resample(x, old, new)
    m = model(x, pos, 4096, 1000, J, "seg")
    e = np.abs(m - y)
    print(f"{old}->{new} n={n}: nout={len(y)} pos[:3]={pos[:3]} pos[-1]={pos[-1]:.4f} step={pos[1]-pos[0]:.6f}")
    print("   err profile (10 chunks, max):", np.array([c.max() for c in np.array_split(e, 10)]))
    # impulse in the middle: compare
    xi = np.zeros(n); xi[n // 2] = 1; yi, _ = praat_resample(xi, old, new); mi = model(xi, pos, 4096, 1000, J, "seg")
    k = np.argmax(np.abs(yi))
    print("   impulse praat:", yi[k-3:k+4]); print("   impulse model:", mi[k-3:k+4])
