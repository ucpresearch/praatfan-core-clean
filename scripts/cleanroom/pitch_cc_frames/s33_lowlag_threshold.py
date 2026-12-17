"""s33: where does the 'deeper interpolation' start? Sinusoid + noise with period 2.1..5 samples; for the
candidate nearest the period report which depth rule fits (very_accurate off). sr 16000 and 22050, two floors."""
import numpy as np
from common import *
from model import *
for sr, F in ((16000, 75.0), (22050, 110.5), (16000, 200.0)):
    P = sr / F; M = 2 * int(P // 2) - 2
    rng = np.random.default_rng(1); n = 3000
    out = []
    for per in np.arange(2.1, 5.0, 0.1):
        x = 0.3 * np.sin(2 * np.pi * np.arange(n) / per) + 0.1 * rng.standard_normal(n)
        kinds = set()
        for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=0.0101, maxc=80))[2:8]:
            r = raw_r(x, sr, F, t, Lmax=M)
            for f, s in cands:
                if f > 0 and abs(sr / f - per) < 0.25:
                    tau = sr / f
                    e70 = abs(s - interp_fast(r, tau, 70)); e700 = abs(s - interp_fast(r, tau, min(700, M - int(tau))))
                    kinds.add((round(tau, 3), "d70" if e70 < 1e-12 else "d700" if e700 < 1e-12 else f"neither({e70:.0e},{e700:.0e})"))
        out.append(sorted(kinds))
    print(f"sr {sr} F {F} M {M}:")
    for o in out: print("    ", o)
