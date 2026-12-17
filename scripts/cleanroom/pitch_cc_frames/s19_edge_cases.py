"""s19: individual candidates at the lowest lags (<4) and highest lags (>M-3) with the s17 best variant
(r for lags 0..M, r(-k)=r(k), depth shrunk to the points available on the right)."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
from s17_edges import interp
sr = 16000; n = 4000; F = 75.0
x = lp_noise(n, sr, 9000, 5)
fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80))
P = sr / F; M = 2 * int(P // 2) - 2
k = 0
for t, inten, cands in fr[2:-2]:
    r = raw_r(x, sr, F, t, Lmax=M)
    for f, s in cands:
        if f <= 0: continue
        tau = sr / f
        if tau < 4 or tau > M - 3:
            L = int(round(tau))
            m = interp(r, tau, 70, "mirror", "shrink", 1)
            print(f"lag {tau:.9f} praat {s:.12f} model {m:.12f} diff {s-m:+.2e} | raw r[L-1..L+1] {r[L-1]:.9f} {r[L]:.9f} {r[min(L+1,M)]:.9f}  r[M] {r[M]:.6f}")
            k += 1
    if k > 40: break
