"""s14: residual (Praat strength - model) per candidate on low-passed noise, depth 30, listed by lag,
to look for structure. Also variants of the raw model."""
import numpy as np, itertools
from common import *
from model import *
from s12_model_raw import lp_noise
sr = 16000; n = 2400; F = 75.0
x = lp_noise(n, sr, 1500, 3)
fr = frames(pitch_cc(x, sr, F, 7000, time_step=0.0101, maxc=40))
for t, inten, cands in fr[3:6]:
    r = raw_r(x, sr, F, t)
    print("frame t", t, "c", t * sr - 0.5, "len r", len(r))
    for f, s in sorted(cands):
        if f <= 0: continue
        tau = sr / f
        if tau < 31 or tau > len(r) - 32: continue
        print(f"   lag {tau:9.4f} praat {s:.9f} model {sinc_interp(r, tau, 30):.9f} diff {s - sinc_interp(r, tau, 30):+.2e}")
print("variants: max|err| over mid-lag candidates of frames 2..-2")
res = []
for mlo, mhi, div, Moff, norm in itertools.product((0, 1), (-1, 0), (0,), (-2, -1, 0, 1, 2), ("both", "first")):
    errs = []
    for t, inten, cands in fr[2:-2]:
        r = raw_r(x, sr, F, t, mlo, mhi, div, Moff, norm)
        for f, s in cands:
            if f <= 0: continue
            tau = sr / f
            if tau < 31 or tau > len(r) - 32: continue
            errs.append(s - sinc_interp(r, tau, 30))
    res.append((np.max(np.abs(errs)), mlo, mhi, div, Moff, norm, len(errs)))
res.sort()
for r in res[:8]: print("  ", r)
