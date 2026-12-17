"""s21: candidates with lag in [2,3): is Praat's lag the maximizer of the model interpolation, and what is
the model's max value? Also the same for lag in (M-2, M-1)."""
import numpy as np
from scipy.optimize import minimize_scalar
from common import *
from model import *
from s12_model_raw import lp_noise
from s17_edges import interp
sr = 16000; n = 3000; F = 75.0
x = lp_noise(n, sr, 9000, 5)
fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80))
P = sr / F; M = 2 * int(P // 2) - 2
for t, inten, cands in fr[2:12]:
    r = raw_r(x, sr, F, t, Lmax=M)
    for f, s in cands:
        if f <= 0: continue
        tau = sr / f
        if int(tau) == 2 or (int(tau) == M - 2 and tau - int(tau) > 1e-4):
            g = lambda v: interp(r, v, 70, "mirror", "shrink", 1)
            lo, hi = (1.0001, 3.9999) if tau < 5 else (M - 2.9999, M - 1.0001)
            grid = np.linspace(lo, hi, 3001); vals = np.array([g(v) for v in grid]); j = vals.argmax()
            o = minimize_scalar(lambda v: -g(v), bounds=(grid[max(j - 1, 0)], grid[min(j + 1, 3000)]), method="bounded", options=dict(xatol=1e-13))
            print(f"praat lag {tau:.7f} s {s:.9f} | model at praat lag {g(tau):.9f} | model max {-o.fun:.9f} at {o.x:.7f} | raw r[0..4] {np.round(r[:5],5)} r[M-3..M] {np.round(r[M-3:],5)}")
