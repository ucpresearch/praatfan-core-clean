"""s26: very_accurate = True. Strength at Praat's lag vs windowed sinc of depth d (mirror at 0, skip beyond M).
Which depth fits? Split by floor(lag) zone. Also check frame times/support unchanged vs very_accurate off."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
sr = 16000; n = 5000
x = lp_noise(n, sr, 9000, 5)
for F in (50.0, 75.0):
    P = sr / F; M = 2 * int(P // 2) - 2
    fa = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80, va=True))
    fb = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80, va=False))
    print("F", F, "M", M, "frame times equal:", [a[0] for a in fa] == [b[0] for b in fb], "ncand equal:", [len(a[2]) for a in fa] == [len(b[2]) for b in fb])
    data = []
    for t, inten, cands in fa[2:-2]:
        r = raw_r(x, sr, F, t, Lmax=M)
        data += [(r, sr / f, s) for f, s in cands if f > 0]
    ds = list(range(60, 80)) + [100, 150, 200, 300, 400, 500, 600, 690, 699, 700, 701, 710, 800, 1000, 2000, 5000]
    for lo, hi in ((0, 10), (10, 70), (70, M - 70), (M - 70, M - 10), (M - 10, M)):
        sub = [q for q in data if lo <= q[1] < hi]
        sc = sorted((max(abs(s - interp_fast(r, tau, d)) for r, tau, s in sub), d) for d in ds)
        print(f"   lag zone [{lo},{hi}) n={len(sub)} best depths:", [(f"{e:.1e}", d) for e, d in sc[:4]])
