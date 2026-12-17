"""s07: full profile for the impulse pair: for each a print all candidates of the middle frame."""
import numpy as np, sys
from common import *
sr = 16000; n = 1200; F = 75.0; L0 = int(sys.argv[1]) if len(sys.argv) > 1 else 100
prev = None
for a in range(360, 640):
    x = np.zeros(n); x[a] = 1.0; x[a + L0] = 1.0
    fr = frames(pitch_cc(x, sr, F, sr * 0.45, time_step=0.0101, maxc=30))
    t, inten, c = fr[len(fr) // 2]
    desc = " ".join(f"{sr/f:.4f}:{s:.9f}" for f, s in c if f > 0)
    key = [(round(sr / f, 3), round(s, 6)) for f, s in c if f > 0]
    if key != prev:
        print(f"a {a} (a-c {a-(t*sr-0.5):.1f}) int {inten:.4f} | {desc}")
    prev = key
