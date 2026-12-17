"""s06: two unit impulses at a and a+L0 in silence. For one frame, scan a and print the strength of the
candidate nearest sr/L0. Shows for which a the pair is 'seen' at lag L0, i.e. the first segment's extent."""
import numpy as np
from common import *
sr = 16000; n = 1200
for F in (75.0, 80.0):
    P = sr / F
    for L0 in (10, 50, 100, 150, 200, int(P)):
        rows = []
        for a in range(0, n - L0):
            x = np.zeros(n); x[a] = 1.0; x[a + L0] = 1.0
            p = pitch_cc(x, sr, F, sr * 0.45, time_step=0.0101, maxc=30)
            fr = frames(p)
            i = len(fr) // 2
            t, inten, c = fr[i]
            best = [s for f, s in c if f > 0 and abs(sr / f - L0) < 0.3]
            rows.append((a, max(best) if best else 0.0, len(c)))
        cc = t * sr - 0.5
        seen = [(a, s) for a, s, _ in rows if s > 0]
        print(f"F {F} P {P:.3f} L0 {L0} frame c {cc:.3f} pair seen for a in [{seen[0][0]}, {seen[-1][0]}] count {len(seen)} "
              f" a_first-c {seen[0][0]-cc:.3f} a_last-c {seen[-1][0]-cc:.3f}; a_last+L0-c {seen[-1][0]+L0-cc:.3f}")
        vals = sorted(set(round(s, 12) for a, s in seen))
        print("    distinct strengths:", vals[:8], "..." if len(vals) > 8 else "")
