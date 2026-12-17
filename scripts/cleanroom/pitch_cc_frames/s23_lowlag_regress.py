"""s23: for lag in [2,3) candidates, the model error is linear in changes of r. Print err and, for each
candidate, err divided by the interpolation weight of r(k), k=-3..5, to see if one index explains it.
Also print r[1]-ish frame facts."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
from s20_edge_bruteforce import interp_d
sr = 16000; n = 4000; F = 75.0
x = lp_noise(n, sr, 9000, 5)
fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80))
P = sr / F; M = 2 * int(P // 2) - 2
def weight(tau, k, d=70):
    nl = int(np.floor(tau)); phil = tau - nl; phir = 1 - phil
    if k <= nl: a = phil + (nl - k); phi = phil
    else: a = phir + (k - nl - 1); phi = phir
    return np.sinc(a) * (0.5 + 0.5 * np.cos(np.pi * a / (phi + d)))
for t, inten, cands in fr[2:-2]:
    r = raw_r(x, sr, F, t, Lmax=M)
    for f, s in cands:
        if f <= 0: continue
        tau = sr / f
        if int(tau) == 2:
            err = s - interp_d(r, tau, 70, "mirror")
            print(f"lag {tau:.5f} err {err:+.3e} err/w(k): " + " ".join(f"k={k}:{err/weight(tau,k):+.4f}" for k in range(-2, 6)) + f" | r1..r5 {np.round(r[1:6],4)}")
