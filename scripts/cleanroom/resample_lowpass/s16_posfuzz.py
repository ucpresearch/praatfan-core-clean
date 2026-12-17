"""Step 16: step 15 residual grows ~linearly with n (3e-10 at n=3e5).  Is it floating-point fuzz in the output
POSITIONS (my reading r.xs()*old-0.5) rather than a model error?  Compare position formulas; error profile."""
import numpy as np
from common import praat_resample
from resample_model import *
np.set_printoptions(linewidth=200, precision=3)
for old, new, n in ((16000, 11000, 300000), (22050, 16000, 70000), (16000, 8000, 300001), (44100, 10000, 300000)):
    x = np.random.default_rng(5).standard_normal(n)
    y, pos = praat_resample(x, old, new); f = lowpass(x, old, new); m = len(y); k = np.arange(m)
    step = old / new
    cands = {
        "xs*old-0.5 (as read)": pos,
        "centered: (n-1)/2 + (k-(m-1)/2)*old/new": (n - 1) / 2 + (k - (m - 1) / 2) * step,
        "pos0 + k*old/new, pos0 centered": ((n - 1) / 2 - (m - 1) / 2 * step) + k * step,
        "(x1+k*dx)*old-0.5, x1 centered in time": ((0.5 * n / old - 0.5 * (m - 1) / new) + k / new) * old - 0.5,
    }
    print(f"{old}->{new} n={n} m={m}  m vs n*new/old={n*new/old:.4f}")
    for name, p in cands.items():
        e = np.abs(interpolate(f, p) - y)
        print(f"   {name:45s} max err {e.max():.2e}  by tenths: {np.array([c.max() for c in np.array_split(e, 10)])}  max|p-pos|={np.abs(p-pos).max():.1e}")
