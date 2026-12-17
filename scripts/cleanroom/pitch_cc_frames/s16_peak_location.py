"""s16: how is the candidate's lag found? Compare Praat's lag (sr/frequency) with
 (i) vertex of the parabola through raw r[L-1], r[L], r[L+1]
 (ii) arg max of the depth-D windowed-sinc interpolation (bounded scalar maximization in [L-1, L+1]), D in (70, 700 ...)
White and low-passed noise, mid-range lags only."""
import numpy as np
from scipy.optimize import minimize_scalar
from common import *
from model import *
from s12_model_raw import lp_noise
sr = 16000; n = 4000
for name, x in (("lp4000", lp_noise(n, sr, 4000, 4)), ("white", lp_noise(n, sr, 9000, 5))):
    for va in (False, True):
        F = 61.0
        fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=60, va=va))
        ep = []; em = {30: [], 69: [], 70: [], 71: []}; es = []; nonpeak = 0; tot = 0
        for t, inten, cands in fr[2:-2]:
            r = raw_r(x, sr, F, t)
            for f, s in cands:
                if f <= 0: continue
                tau = sr / f
                if tau < 101 or tau > len(r) - 110: continue
                tot += 1
                L = int(round(tau))
                # which integer lag is the raw local maximum next to tau?
                Ls = [k for k in (int(np.floor(tau)), int(np.ceil(tau))) if r[k] > r[k - 1] and r[k] >= r[k + 1]]
                if not Ls: nonpeak += 1; continue
                L = Ls[0]
                y0, y1, y2 = r[L - 1], r[L], r[L + 1]
                ep.append(tau - (L + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)))
                for D in em:
                    o = minimize_scalar(lambda v: -sinc_interp(r, v, D), bounds=(L - 1, L + 1), method="bounded", options=dict(xatol=1e-13))
                    em[D].append(tau - o.x)
                es.append(s - sinc_interp(r, tau, 70))
        print(f"{name} very_accurate={va}: ncand {tot}, not next to a raw local max: {nonpeak}; strength err at Praat lag (D=70) {np.max(np.abs(es)):.1e}")
        print(f"    lag - parabola vertex: max {np.max(np.abs(ep)):.2e} median {np.median(np.abs(ep)):.2e}")
        for D in em: print(f"    lag - argmax sinc depth {D}: max {np.max(np.abs(em[D])):.2e} median {np.median(np.abs(em[D])):.2e}")
