"""s20: brute force for the extreme-lag candidates that s19 could not fit: floor(lag) == 2 and floor(lag) == M-2.
For each try depth d = 1..70, left mirror/skip, raw extent M..M+2; report combos fitting ALL such candidates < 1e-12."""
import numpy as np, itertools
from common import *
from model import *
from s12_model_raw import lp_noise
sr = 16000; n = 6000; F = 75.0
x = lp_noise(n, sr, 9000, 5)
fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80))
P = sr / F; M = 2 * int(P // 2) - 2

def interp_d(r, tau, d, left):
    nl = int(np.floor(tau)); nr = nl + 1; phil = tau - nl; phir = 1 - phil
    tot = 0.0
    for n in range(1, d + 1):
        for idx, phi in ((nl - n + 1, phil), (nr + n - 1, phir)):
            if idx < 0:
                if left == "mirror": idx = -idx
                else: continue
            if idx >= len(r): continue
            a = phi + n - 1
            tot += r[idx] * np.sinc(a) * (0.5 + 0.5 * np.cos(np.pi * a / (phi + d)))
    return tot

for zone, test in (("floor(lag)==2", lambda tau: int(tau) == 2), ("floor(lag)==3", lambda tau: int(tau) == 3), ("floor(lag)==M-2", lambda tau: int(tau) == M - 2 and tau - int(tau) > 1e-4),
                   ("floor(lag)==M-3", lambda tau: int(tau) == M - 3)):
    out = []
    for k, d, left in itertools.product((0, 1, 2, 3), range(1, 71), ("mirror", "skip")):
        errs = []
        for t, inten, cands in fr[2:-2]:
            r = raw_r(x, sr, F, t, Lmax=M + k)
            errs += [s - interp_d(r, sr / f, d, left) for f, s in cands if f > 0 and test(sr / f)]
        out.append((np.max(np.abs(errs)) if errs else 9, k, d, left, len(errs)))
    out.sort()
    print(zone, "best:", [(f"{e:.1e}", f"Lmax=M+{k}", f"d={d}", left, n_) for e, k, d, left, n_ in out[:4]])
