"""s13 (v2, after s15 fixed the mean window; v1 plateaued at 3e-4 for every depth because of the wrong mean):
evaluate the windowed-sinc interpolation at Praat's own candidate lags, for several depths and window
variants; residual vs Praat strength. Candidates with lag in [101, len-110] only (full depth available)."""
import numpy as np, sys
from common import *
from model import *
from s12_model_raw import lp_noise
sr = 16000; n = 6000
depths = (1, 2, 5, 10, 20, 30, 40, 50, 60, 68, 69, 70, 71, 72, 80, 100)
for name, x in (("lp1500", lp_noise(n, sr, 1500, 3)), ("lp4000", lp_noise(n, sr, 4000, 4)), ("white", lp_noise(n, sr, 9000, 5))):
    for F in (50.0, 61.0):
        fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=60))
        for wtype in ("boersma", "half", "int"):
            line = []
            for D in depths:
                errs = []
                for t, inten, cands in fr[2:-2]:
                    r = raw_r(x, sr, F, t)
                    for f, s in cands:
                        if f <= 0: continue
                        tau = sr / f
                        if tau < 101 or tau > len(r) - 110: continue
                        errs.append(s - sinc_interp(r, tau, D, wtype))
                line.append(f"{D}:{np.max(np.abs(errs)):.1e}")
            print(name, "F", F, wtype, "ncand", len(errs), "max|err| by depth:", " ".join(line))
