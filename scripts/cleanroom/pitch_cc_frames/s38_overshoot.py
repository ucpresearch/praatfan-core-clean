"""s38: strengths above 1: 1/s or 2-s? Scan pure sinusoids (period 3.4..40 samples, non-integer) for the largest
model overshoot and compare."""
import numpy as np
from common import *
from model import *
sr, F, ts = 16000, 77.0, 0.0101
n = 2500; P = sr / F; M = 2 * int(P // 2) - 2
best = []
for per in np.arange(3.45, 40, 0.37):
    y = 0.5 * np.sin(2 * np.pi * np.arange(n) / per)
    fr = frames(pitch_cc(y, sr, F, sr * 0.49, time_step=ts, maxc=400))
    t, inten, cands = fr[3]
    pred, r = candidates(y, sr, F, t)
    pc = [(sr / f, s) for f, s in cands if f > 0]
    for lag, s, L, v in pred:
        if s > 1.0 and L < M - 2:
            hit = [q for q in pc if abs(q[0] - lag) < 1e-3]
            if hit: best.append((s, hit[0][1], lag))
best.sort(reverse=True)
print("overshoot cases", len(best))
for s, ps, lag in best[:6]: print(f"   lag {lag:.3f} model s {s:.14f} praat {ps:.14f} | praat-1/s {ps-1/s:+.1e} | praat-(2-s) {ps-(2-s):+.1e}")
