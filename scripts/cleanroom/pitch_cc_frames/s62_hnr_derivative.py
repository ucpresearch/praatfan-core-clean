"""s62: localise the ppw>1 model error. For one frame, numerical derivative of r_h with respect to each sample
x[b] (Praat) minus the same derivative of the model (mean = 'P' window, Nraw = floor(P)+1). Where the difference
is not ~0, the model treats sample b wrongly. Printed as runs over b - k."""
import numpy as np, sys
from common import *
from s59_hnr_extent import best_strength
sr = 16000; F = 75.0; ts = 0.0101; P = sr / F
ppw = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
rng = np.random.default_rng(3)
n = int(sr * (0.06 + (ppw + 1) / F)); tt = np.arange(n) / sr
x = sum(np.sin(2 * np.pi * h * (F / 0.55) * tt + h) / h for h in range(1, 6)) * 0.1 + 0.02 * rng.standard_normal(n) + 0.3 * tt / tt[-1]
i = 2
def praat(y):
    h = call(mk(y, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw); v = h.values[0][i]
    return call(h, "Get time from frame number", i + 1), 1 / (1 + 10 ** (-v / 10))
t, r0 = praat(x); c = t * sr - 0.5; k = int(np.floor(c)); hw = (ppw + 1) / 2 * P
mean = sys.argv[2] if len(sys.argv) > 2 else "P"
m0 = best_strength(x, sr, F, t, ppw, mean, int(P) + 1, int(P))
print(f"ppw {ppw} c {c:.2f} k {k} hw {hw:.1f} r_h {r0:.9f} model {m0:.9f} diff {r0-m0:+.2e}")
eps = 1e-4; prof = []
for b in range(k - int(hw) - 6, k + int(hw) + 7):
    y = x.copy(); y[b] += eps
    prof.append(((praat(y)[1] - r0) / eps, (best_strength(y, sr, F, t, ppw, mean, int(P) + 1, int(P)) - m0) / eps))
prof = np.array(prof); d = prof[:, 0] - prof[:, 1]; bs = np.arange(k - int(hw) - 6, k + int(hw) + 7) - k
print("scale of derivative:", np.abs(prof[:, 0]).max())
runs = []
for b, v in zip(bs, d):
    key = abs(v) > 2e-6
    if runs and runs[-1][2] == key: runs[-1][1] = b; runs[-1][3].append(v)
    else: runs.append([b, b, key, [v]])
for a, b, key, vals in runs:
    print(f"   b-k {a:+d}..{b:+d}: {'DIFFERENT' if key else 'same'} (n={len(vals)}, mean diff {np.mean(vals):+.2e}, min {np.min(vals):+.2e}, max {np.max(vals):+.2e})")
