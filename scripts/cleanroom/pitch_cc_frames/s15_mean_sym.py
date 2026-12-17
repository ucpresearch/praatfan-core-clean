"""s15: s14 found frames of length 2*floor(P)+2 misfit by ~5e-4 with mean over [lo+1,hi]. Hypothesis: mean
over [floor(c)-floor(P)+1, floor(c)+floor(P)] (2*floor(P) samples). Residual per frame, several signals/F."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
sr = 16000; n = 3000
for F in (75.0, 77.0, 93.0, 110.5):
    for dc in (0.0, 0.3):
        x = lp_noise(n, sr, 1500, 3) + dc
        fr = frames(pitch_cc(x, sr, F, 7000, time_step=0.0101, maxc=40))
        worst = {}
        for t, inten, cands in fr[2:-2]:
            for key, kw in (("lo+1", dict(mean_lo=1)), ("sym", dict())):
                r = raw_r(x, sr, F, t, **kw)
                errs = [s - sinc_interp(r, sr / f, 30) for f, s in cands if f > 0 and 31 <= sr / f <= len(r) - 32]
                s_, e_ = frame_bounds(sr, F, t)
                worst.setdefault((key, e_ - s_ + 1), []).append(np.max(np.abs(errs)))
        print(f"F {F} dc {dc}: " + "; ".join(f"mean={k[0]} framelen={k[1]} nframes={len(v)} max|err|={max(v):.1e}" for k, v in sorted(worst.items())))
