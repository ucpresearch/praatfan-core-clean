"""s08: pair of unit impulses at (450,550) + third impulse 0.5 at b. Strength of the lag-100 candidate
in the frame at t*sr=600 (c=599.5), as a function of b. Runs of equal strength show membership of b in
(mean window, segment 1, segment 2)."""
import numpy as np, sys
from common import *
sr = 16000; n = 1200; F = float(sys.argv[1]) if len(sys.argv) > 1 else 75.0
L0 = 100; a = 450
prev = None; start = None
def get(b):
    x = np.zeros(n); x[a] = 1.0; x[a + L0] = 1.0
    if b is not None: x[b] += 0.5
    fr = frames(pitch_cc(x, sr, F, sr * 0.45, time_step=0.0101, maxc=30))
    t, inten, c = fr[len(fr) // 2]
    best = [s for f, s in c if f > 0 and abs(sr / f - L0) < 0.3]
    return t, (max(best) if best else 0.0)
t, s0 = get(None)
print("F", F, "P", sr / F, "frame c", t * sr - 0.5, "no third impulse:", s0)
runs = []
for b in range(360, 840):
    if b in (a, a + L0): continue
    _, s = get(b)
    k = round(s, 5)
    if k != prev:
        runs.append([b, b, s]); prev = k
    else:
        runs[-1][1] = b
for r in runs: print(f"  b {r[0]}..{r[1]}  strength {r[2]:.9f}")
