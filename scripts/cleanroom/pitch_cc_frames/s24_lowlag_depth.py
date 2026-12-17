"""s24: lag in [2,3) candidates: max error over them as a function of depth d (mirror), raw extent M or full."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
from s20_edge_bruteforce import interp_d
sr = 16000; n = 4000; F = 75.0
x = lp_noise(n, sr, 9000, 5)
fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80))
P = sr / F; M = 2 * int(P // 2) - 2
for Lmax in (M, None):
    line = []
    for d in (70, 100, 140, 150, 180, 200, 207, 208, 209, 210, 211, 212, 213, 214, 220, 250, 300, 400, 1000, 5000):
        errs = []
        for t, inten, cands in fr[2:-2]:
            r = raw_r(x, sr, F, t, Lmax=Lmax)
            errs += [s - interp_d(r, sr / f, d, "mirror") for f, s in cands if f > 0 and int(sr / f) == 2]
        line.append(f"{d}:{np.max(np.abs(errs)):.1e}")
    print("Lmax", Lmax, " ".join(line))
