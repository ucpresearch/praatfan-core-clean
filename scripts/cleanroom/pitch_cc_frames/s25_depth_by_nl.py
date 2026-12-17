"""s25: for each floor(lag)=nl with candidates, which single depth d (left mirrored, raw lags 0..M, terms
beyond M skipped) fits all candidates of that nl to <1e-12? Several floors (M differs)."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
from s20_edge_bruteforce import interp_d
sr = 16000; n = 5000
x = lp_noise(n, sr, 9000, 5)
for F in (75.0, 110.5, 200.0, 400.0):
    fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80))
    P = sr / F; M = 2 * int(P // 2) - 2
    by = {}
    for t, inten, cands in fr[2:-2]:
        r = raw_r(x, sr, F, t, Lmax=M)
        for f, s in cands:
            if f > 0: by.setdefault(int(sr / f), []).append((r, sr / f, s))
    out = []
    for nl in sorted(by):
        fits = [d for d in range(1, 2 * M + 2) if max(abs(s - interp_d(r, tau, d, "mirror")) for r, tau, s in by[nl]) < 1e-12]
        out.append(f"{nl}:{fits if len(fits) < 4 else str(fits[0]) + '..' + str(fits[-1])}")
    print(f"F {F} M {M}: nl:depths_that_fit ->", " ".join(out))
