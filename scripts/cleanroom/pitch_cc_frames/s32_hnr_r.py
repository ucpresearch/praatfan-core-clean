"""s32: invert HNR (cc, ppw=1) to r_h = 1/(1+10^(-h/10)) and compare per frame with Pitch (cc)
(vt 0, oc 0, costs 0, ceiling Nyquist) candidates, very_accurate off/on, and with the raw model r."""
import numpy as np
from common import *
from model import *
sr = 16000; n = 6000
rng = np.random.default_rng(2)
t = np.arange(n) / sr
x = 0.4 * np.sin(2 * np.pi * 140 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t)) + 0.05 * rng.standard_normal(n)
x[:1500] *= 0.02
ts, F, sil = 0.01, 75.0, 0.1
h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, sil, 1.0)
hv = h.values[0]
for va in (False, True):
    p = call(mk(x, sr), "To Pitch (cc)", ts, F, 15, va, sil, 0.0, 0.0, 0.0, 0.0, sr / 2)
    print("very_accurate", va)
    for i in range(8, 20):
        fr = p.get_frame(i + 1); c = fr.selected
        rh = 1 / (1 + 10 ** (-hv[i] / 10))
        tt = p.get_time_from_frame_number(i + 1)
        r = raw_r(x, sr, F, tt, Lmax=2 * int(sr / F // 2) - 2)
        tau = sr / c.frequency if c.frequency else 0
        L = int(round(tau))
        best = max(k.strength for k in fr.candidates)
        print(f"  frame {i} hnr {hv[i]:.6f} r_h {rh:.9f} | pitch selected lag {tau:.4f} s {c.strength:.9f} (max cand {best:.9f}) | raw r[L] {r[L] if L else 0:.9f} raw max {r[2:].max():.9f} at {r[2:].argmax()+2}")
