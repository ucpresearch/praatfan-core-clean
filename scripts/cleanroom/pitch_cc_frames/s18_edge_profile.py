"""s18: error vs lag near both ends for a few variants, to see where it starts and how it grows."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
from s17_edges import interp
sr = 16000; n = 4000; F = 75.0
x = lp_noise(n, sr, 9000, 5)
fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80))
P = sr / F; M = 2 * int(P // 2) - 2
rows = {}
for t, inten, cands in fr[2:-2]:
    for f, s in cands:
        if f <= 0: continue
        tau = sr / f
        e = []
        for (k, left, right, sm) in ((99, "skip", "skip", 1), (99, "mirror", "skip", 1), (0, "mirror", "skip", 1), (0, "mirror", "shrink", 1), (0, "shrink", "shrink", 1)):
            r = raw_r(x, sr, F, t, Lmax=M + k)
            e.append(s - interp(r, tau, 70, left, right, sm) if tau < len(r) - 1 else np.nan)
        rows.setdefault(int(tau), []).append(e)
print("lag bin: max|err| for variants [full/skip/skip, full/mirror/skip, M/mirror/skip, M/mirror/shrink, M/shrink/shrink]")
for L in sorted(rows):
    if L < 8 or 60 <= L <= 74 or L > M - 76:
        if L % 3 == 0 or L < 8 or 66 <= L <= 72 or L > M - 6 or (M - 73 <= L <= M - 66):
            print(L, " ".join(f"{v:.1e}" for v in np.nanmax(np.abs(np.array(rows[L])), 0)))
