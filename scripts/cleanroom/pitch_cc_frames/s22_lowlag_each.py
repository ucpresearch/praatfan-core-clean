"""s22: per-candidate diagnosis for lag in [2,3): error with the s17 model, frame length, raw r, and the best
depth per candidate (mirror or skip)."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
from s20_edge_bruteforce import interp_d
sr = 16000; n = 4000; F = 75.0
x = lp_noise(n, sr, 9000, 5)
fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80))
P = sr / F; M = 2 * int(P // 2) - 2
for t, inten, cands in fr[2:-2]:
    r = raw_r(x, sr, F, t, Lmax=M)
    s_, e_ = frame_bounds(sr, F, t)
    for f, s in cands:
        if f <= 0: continue
        tau = sr / f
        if int(tau) == 2:
            best = min((abs(s - interp_d(r, tau, d, left)), d, left) for d in range(1, 200) for left in ("mirror", "skip"))
            print(f"len {e_-s_+1} lag {tau:.6f} err70 {s - interp_d(r, tau, 70, 'mirror'):+.2e} best {best[0]:.1e} d={best[1]} {best[2]} r[1..4] {np.round(r[1:5],4)} ncand {len(cands)}")
