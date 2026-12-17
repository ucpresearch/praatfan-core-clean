"""s44: scan the relative tolerance of the golden-start Brent of s43 (absolute part t in {0, 1e-10, 1e-20});
count candidates whose lag equals Praat's to 1e-12."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
from s43_brent_golden_start import localmin
sr, F = 16000, 61.0; n = 3000
P = sr / F; M = 2 * int(P // 2) - 2
x = lp_noise(n, sr, sr, 5)
items = []
for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=0.0101, maxc=400))[1:-1]:
    pred, r = candidates(x, sr, F, t)
    pc = [(sr / f, f, s) for f, s in cands if f > 0]
    for lag, s, L, v in pred:
        if 75 < L < M - 75:
            hit = [q for q in pc if abs(q[0] - lag) < 1e-3]
            if hit: items.append((r, L, hit[0][0]))
res = []
for eps in [2e-8, 2.5e-8, 3e-8, 3.5e-8, 4e-8, 5e-8, 6e-8, 7e-8, 1e-7, 2e-7, 3e-7, 5e-7, 1e-6, 3e-6, 1e-5]:
    for tt in (0.0, 1e-10):
        exact = sum(abs(localmin(lambda u: -interp_fast(r, u, 70), L - 1.0, L + 1.0, eps, tt)[0] - plag) < 1e-12 for r, L, plag in items)
        res.append((exact, eps, tt))
res.sort(reverse=True)
print("n", len(items), "best (equal count, eps, t):", res[:8])
