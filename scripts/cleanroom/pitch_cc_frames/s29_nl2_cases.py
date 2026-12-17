"""s29: all floor(lag)==2 candidates on white noise (very_accurate off): which depth fits (70 or 700-rule),
with raw r(1..4), strength rank within the frame, and the frame's max strength."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
sr = 16000; n = 9000; F = 75.0
P = sr / F; M = 2 * int(P // 2) - 2
x = lp_noise(n, sr, 9000, 7)
for t, inten, cands in frames(pitch_cc(x, sr, F, 7900.0, time_step=0.0101, maxc=80))[2:-2]:
    r = raw_r(x, sr, F, t, Lmax=M)
    voiced = sorted([(s, f) for f, s in cands if f > 0], reverse=True)
    for rank, (s, f) in enumerate(voiced):
        tau = sr / f; nl = int(tau)
        if nl == 2:
            e70 = abs(s - interp_fast(r, tau, 70)); e700 = abs(s - interp_fast(r, tau, min(700, M - nl)))
            print(f"lag {tau:.4f} s {s:.5f} rank {rank} of {len(voiced)} fit70 {e70:.0e} fit700 {e700:.0e} r1..4 {np.round(r[1:5],3)} intensity {inten:.3f} top s {voiced[0][0]:.4f}")
