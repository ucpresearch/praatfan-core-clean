"""s10: impulse pair (400, 400+L0), F=75 frame c=599.5: which L0 give a candidate near lag L0? (max lag)"""
import numpy as np, sys
from common import *
sr = 16000; n = 1200
for F in (75.0, 80.0, 100.0):
    print("F", F, "P", sr / F)
    for L0 in list(range(2, 8)) + list(range(int(sr / F) - 12, int(sr / F) + 8)):
        a = 600 - int(sr / F) + 10
        x = np.zeros(n); x[a] = 1.0; x[a + L0] = 1.0
        fr = frames(pitch_cc(x, sr, F, sr * 0.5, time_step=0.0101, maxc=30))
        t, inten, c = fr[len(fr) // 2]
        print(f"   L0 {L0} c {t*sr-0.5}: " + " ".join(f"{sr/f:.4f}:{s:.6f}" for f, s in c if f > 0))
