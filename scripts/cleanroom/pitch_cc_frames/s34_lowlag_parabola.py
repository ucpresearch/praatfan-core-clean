"""s34: hypothesis: the deeper interpolation is chosen from a first-pass lag estimate. Compute the 3-point
parabola vertex v through raw r at the raw local max next to the candidate; classify candidates as d70/d700 (by
fit) and report the range of v (and of the refined lag) in each class. Period scanned 3.0..3.8, noise added."""
import numpy as np
from common import *
from model import *
sr, F = 16000, 100.0
P = sr / F; M = 2 * int(P // 2) - 2
rng = np.random.default_rng(1); n = 3000
cls = {"d70": [], "d700": [], "neither": []}
for per in np.arange(3.0, 3.8, 0.004):
    x = 0.3 * np.sin(2 * np.pi * np.arange(n) / per) + 0.1 * rng.standard_normal(n)
    for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=0.0101, maxc=80))[2:6]:
        r = raw_r(x, sr, F, t, Lmax=M)
        for f, s in cands:
            if f > 0 and abs(sr / f - per) < 0.3:
                tau = sr / f
                Ls = [k for k in (int(np.floor(tau)), int(np.ceil(tau))) if r[k] > r[k - 1] and r[k] >= r[k + 1]]
                if not Ls: continue
                L = Ls[0]; y0, y1, y2 = r[L - 1], r[L], r[L + 1]
                v = L + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
                e70 = abs(s - interp_fast(r, tau, 70)); e700 = abs(s - interp_fast(r, tau, min(700, M - int(tau))))
                cls["d70" if e70 < 1e-12 else "d700" if e700 < 1e-12 else "neither"].append((v, tau))
for k, a in cls.items():
    if a:
        a = np.array(a); print(f"{k}: n={len(a)} parabola-vertex lag range [{a[:,0].min():.5f}, {a[:,0].max():.5f}]  refined lag range [{a[:,1].min():.5f}, {a[:,1].max():.5f}]")
print("sr/(0.3 sr) =", 1 / 0.3)
