"""s01: first look at To Pitch (cc) output: frame count, times, candidates."""
import numpy as np
from common import *
rng = np.random.default_rng(1)
sr = 16000
n = 4000
x = rng.standard_normal(n) * 0.1
for F in (75, 100):
    p = pitch_cc(x, sr, F, 600)
    fr = frames(p)
    print("F", F, "nframes", len(fr), "t1", fr[0][0], "dt", fr[1][0] - fr[0][0], "dur", n / sr)
    t, inten, c = fr[5]
    print(" frame5 t", t, "intensity", inten)
    for f, s in c: print("   ", f, s, "lag", sr / f if f else None)
