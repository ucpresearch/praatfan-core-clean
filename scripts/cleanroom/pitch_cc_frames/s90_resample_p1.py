"""s90: Sound 'Resample' with precision 1. Output count, start time, and values compared with rules:
linear interpolation of the input at the output sample times, with different treatments outside the input centres."""
import numpy as np, itertools
from common import *
rng = np.random.default_rng(8)
def rs(x, sr, new, prec=1):
    s = call(mk(x, sr), "Resample", new, prec)
    return s.values[0].copy(), s.xmin, s.xmax, s.x1, s.dx
cnt = {}; tot = 0; res = {}
for sr, new, n in itertools.product((16000, 11025, 8000, 44100), (22050, 16000, 10000, 48000, 11000, 7000, 32000), (1000, 1237, 400)):
    if new == sr: continue
    x = rng.standard_normal(n) * 0.1; y, xmin, xmax, x1, dx = rs(x, sr, new); tot += 1
    for name, pn in {"round(n*new/sr)": int(np.floor(n * new / sr + 0.5)), "floor(n*new/sr)": int(np.floor(n * new / sr)), "ceil(n*new/sr)": int(np.ceil(n * new / sr))}.items():
        cnt[name] = cnt.get(name, 0) + (pn == len(y))
    dur = n / sr
    cnt["x1 = (dur - (ny-1)/new)/2"] = cnt.get("x1 = (dur - (ny-1)/new)/2", 0) + (abs(x1 - 0.5 * (dur - (len(y) - 1) / new)) < 1e-13)
    cnt["x1 = 0.5/new"] = cnt.get("x1 = 0.5/new", 0) + (abs(x1 - 0.5 / new) < 1e-13)
    cnt["xmax = dur"] = cnt.get("xmax = dur", 0) + (abs(xmax - dur) < 1e-13 and xmin == 0)
    if new > sr:   # upsampling: compare with linear interpolation
        pos = (x1 + np.arange(len(y)) * dx) * sr - 0.5          # position in input index units
        inside = (pos >= 0) & (pos <= n - 1)
        lin = np.interp(pos, np.arange(n), x)
        e_in = np.max(np.abs(y[inside] - lin[inside]))
        out = ~inside
        z = np.concatenate([[0.0], x, [0.0]]); lin0 = np.interp(pos + 1, np.arange(n + 2), z)   # zero just outside
        res[(sr, new, n)] = (e_in, float(np.max(np.abs(y[out] - lin[out]))) if out.any() else 0.0, float(np.max(np.abs(y[out] - lin0[out]))) if out.any() else 0.0, int(out.sum()), [f"{p:+.3f}:{v/x[0] if p < 0 else v/x[-1]:.6f}" for p, v in zip(pos[out] - np.where(pos[out] < 0, 0, n - 1), y[out])])
print(f"{tot} (sr, new rate, n) settings")
for k, v in cnt.items(): print(f"   {k}: {v}/{tot}")
print("upsampling: max |y - linear interp| inside the input centres; outside: vs clamp to end sample, vs linear towards 0 one sample out; outside points as offset:value/end sample")
for k, v in res.items(): print(f"   {k}: inside {v[0]:.1e} | outside n={v[3]} clamp {v[1]:.1e} zero {v[2]:.1e} | {v[4][:4]}")
