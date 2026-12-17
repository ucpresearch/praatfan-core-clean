"""s37: (1) which predicted local maxima does Praat keep? min raw r[L] among kept vs max among dropped (excluding
L = M-1), for voicing thresholds 0, 0.2, 0.45, 0.8. (2) strengths > 1: 1/s or 2-s? Use a signal with big overshoot."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
sr, F, ts = 16000, 77.0, 0.0101
n = 4000; P = sr / F; M = 2 * int(P // 2) - 2
x = lp_noise(n, sr, sr, 5)
for vt in (0.0, 0.2, 0.45, 0.8):
    kept = []; drop = []; 
    for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400, vt=vt))[1:-1]:
        pred, r = candidates(x, sr, F, t)
        pc = [(sr / f, s) for f, s in cands if f > 0]
        for lag, s, L, v in pred:
            if L >= M - 2: continue
            hit = [q for q in pc if abs(q[0] - lag) < 1e-3]
            (kept if hit else drop).append((r[L], s))
    kept = np.array(kept).reshape(-1, 2); drop = np.array(drop).reshape(-1, 2)
    print(f"vt {vt}: kept {len(kept)} min raw r[L] {kept[:,0].min() if len(kept) else None} (min refined s {kept[:,1].min() if len(kept) else None}); dropped {len(drop)} max raw r[L] {drop[:,0].max():.6f} max refined s {drop[:,1].max():.6f}")
# (2) overshoot: sparse impulse train with period 100 -> interpolated peak can exceed 1?
rng = np.random.default_rng(0)
best = []
for trial in range(40):
    y = np.zeros(n); y[::100] = 1.0; y += 0.02 * rng.standard_normal(n)
    y[rng.integers(0, n, 30)] += 0.3
    for t, inten, cands in frames(pitch_cc(y, sr, F, sr * 0.49, time_step=ts, maxc=400))[1:-1]:
        pred, r = candidates(y, sr, F, t)
        pc = [(sr / f, s) for f, s in cands if f > 0]
        for lag, s, L, v in pred:
            if s > 1.0 and L < M - 2:
                hit = [q for q in pc if abs(q[0] - lag) < 1e-3]
                if hit: best.append((s, hit[0][1]))
best.sort(reverse=True)
print("overshoot cases", len(best))
for s, ps in best[:5]: print(f"   model s {s:.12f} praat {ps:.12f} | 1/s {1/s:.12f} (diff {ps-1/s:+.1e}) | 2-s {2-s:.12f} (diff {ps-(2-s):+.1e})")
