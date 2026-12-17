"""s30: Harmonicity (cc): number of frames and first frame time vs duration, sr, time step, floor, ppw.
Compare with Pitch (cc) grids, and fit rules."""
import numpy as np, itertools
from common import *
rng = np.random.default_rng(0)
rows = []
for sr, n, ts, F, ppw in itertools.product((16000, 22050, 8000), (3000, 3517, 5001), (0.01, 0.0037, 0.0101), (75.0, 93.0, 110.5, 61.0), (1.0, 2.0, 3.0, 4.5, 0.5, 1.5, 0.25)):
    x = rng.standard_normal(n) * 0.1
    try:
        h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, 0.1, ppw)
    except Exception as e:
        rows.append((sr, n, ts, F, ppw, None, None)); continue
    nf = call(h, "Get number of frames"); t1 = call(h, "Get time from frame number", 1)
    rows.append((sr, n, ts, F, ppw, nf, t1))
fails = [r for r in rows if r[5] is None]
print("settings", len(rows), "errors", len(fails), fails[:5])
rows = [r for r in rows if r[5] is not None]
# rule family: window duration W = a*ppw/F (+ b/F); nf = floor((dur - W)/ts) + 1 ; t1 = (dur - (nf-1)*ts)/2
best = []
for a, b, extra in itertools.product((0.5, 1, 1.5, 2, 3), (0, 0.5, 1, 2), (0, 1)):
    ok = 0; okt = 0
    for sr, n, ts, F, ppw, nf, t1 in rows:
        dur = n / sr
        W = a * ppw / F + b / F
        nfp = int(np.floor((dur - W) / ts + 1e-12)) + 1 + extra
        t1p = 0.5 * dur - 0.5 * (nfp - 1) * ts
        ok += nfp == nf; okt += abs(t1p - t1) < 1e-12 and nfp == nf
    best.append((ok, okt, f"W = {a}*ppw/F + {b}/F, extra {extra}"))
best.sort(reverse=True)
for b in best[:6]: print(b, "of", len(rows))
for r in rows[:14]: print(r, "dur", r[1] / r[0])
