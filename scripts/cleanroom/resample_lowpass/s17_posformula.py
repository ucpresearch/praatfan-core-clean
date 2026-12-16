"""Step 17: which floating-point formula for the output position reproduces Praat to rounding level at large n?
Uses the x1/dx that Praat itself reports for input (s) and output (r).  Family: a few orderings of the same maths."""
import numpy as np, parselmouth
from parselmouth.praat import call
from resample_model import *
for old, new, n in ((16000, 11000, 300000), (22050, 16000, 70000), (16000, 8000, 300001), (44100, 10000, 300000), (48000, 11000, 123457), (8000, 5000, 99999)):
    x = np.random.default_rng(5).standard_normal(n)
    s = parselmouth.Sound(x, sampling_frequency=old); r = call(s, "Resample", new, 50); y = r.values[0]
    m = len(y); k = np.arange(m); f = lowpass(x, old, new)
    k1 = np.arange(1, m + 1)
    c = {
        "xs()*old-0.5": r.xs() * old - 0.5,
        "(r.x1+k*r.dx-s.x1)/s.dx": (r.x1 + k * r.dx - s.x1) / s.dx,
        "(r.x1+(k1-1)*r.dx-s.x1)/s.dx (k1 1-based)": (r.x1 + (k1 - 1) * r.dx - s.x1) / s.dx,
        "(r.x1+k*r.dx-s.x1)*old": (r.x1 + k * r.dx - s.x1) * old,
        "(r.x1-s.x1)/s.dx + k*(r.dx/s.dx)": (r.x1 - s.x1) / s.dx + k * (r.dx / s.dx),
        "(r.x1-s.x1)/s.dx + k*old/new": (r.x1 - s.x1) / s.dx + k * old / new,
        "(r.x1+k/new-s.x1)/s.dx": (r.x1 + k / new - s.x1) / s.dx,
        "1-based: (r.x1+k*r.dx-s.x1)/s.dx+1, then -1": ((r.x1 + k * r.dx - s.x1) / s.dx + 1.0) - 1.0,
        "1-based, (k1-1): ((k1-1)*r.dx+r.x1-s.x1)/s.dx+1-1": (((k1 - 1) * r.dx + r.x1 - s.x1) / s.dx + 1.0) - 1.0,
    }
    print(f"{old}->{new} n={n} m={m}  s.x1*old={s.x1*old!r} r.x1*new={r.x1*new!r} r.dx*new-1={r.dx*new-1:.1e}")
    for name, p in c.items():
        print(f"   {name:52s} max err {np.abs(interpolate(f, p) - y).max():.2e}")
