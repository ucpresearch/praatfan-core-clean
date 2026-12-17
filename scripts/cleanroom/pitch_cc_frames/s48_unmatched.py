"""s48: the 4 runs of s39 with one unmatched candidate each: print the unmatched Praat candidate and the nearest
prediction, and the model's interpolated value at Praat's lag."""
import numpy as np
from common import *
from model import *
from s35_full_candidates import signals
for sr, F, ts, name in ((11025, 110.5, 0.0101, "lp"), (8000, 93.0, 0.0101, "integer_period"), (8000, 110.5, 0.00737, "white"), (44100, 75.0, 0.0101, "white")):
    n = int(0.12 * sr); x = signals(sr, n)[name]; P = sr / F; M = 2 * int(P // 2) - 2
    for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400))[1:-1]:
        pred, r = candidates(x, sr, F, t)
        for f, s in cands:
            if f <= 0: continue
            lag = sr / f; j = int(np.argmin([abs(lag - q[0]) for q in pred]))
            if abs(lag - pred[j][0]) >= 1e-3:
                D = 700 if pred[j][3] < 10 / 3 else 70
                print(f"sr {sr} F {F} {name} M {M}: praat lag {lag:.6f} s {s:.12f} | nearest pred lag {pred[j][0]:.6f} s {pred[j][1]:.12f} raw L {pred[j][2]} vertex {pred[j][3]:.4f} | model at praat lag {interp_rule(r, lag, M, D):.12f} | raw r[L-2..L+2] {np.round(r[pred[j][2]-2:pred[j][2]+3], 6)}")
