"""s40: candidates at the last lags (floor(lag) >= M-2), unexplained by s17/s20. Compare Praat (lag, s) with
(a) parabola vertex/value through raw r[L-1..L+1] for L=M-2, M-1; (b) raw (L, r[L]); (c) windowed sinc depth 1,2,3."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
sr, F, ts = 16000, 77.0, 0.0101
n = 6000; P = sr / F; M = 2 * int(P // 2) - 2
x = lp_noise(n, sr, sr, 5)
k = 0
print("M", M)
for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400))[1:-1]:
    r = raw_r(x, sr, F, t, Lmax=M + 3)
    for f, s in cands:
        if f > 0 and sr / f > M - 2.5:
            tau = sr / f
            desc = []
            for L in (M - 2, M - 1):
                y0, y1, y2 = r[L - 1], r[L], r[L + 1]
                if y1 > y0 and y1 >= y2:
                    den = y0 - 2 * y1 + y2
                    desc.append(f"rawmax L={L} r={y1:.9f} parab lag {L + 0.5*(y0-y2)/den:.6f} val {y1 - 0.125*(y2-y0)**2/den:.9f}")
            sincs = " ".join(f"d{d}:{interp_fast(r[:M+1], tau, d):.9f}" for d in (1, 2, 3))
            print(f"praat lag {tau:.9f} s {s:.9f} | {' ; '.join(desc)} | sinc at praat lag {sincs}")
            k += 1
    if k > 14: break
