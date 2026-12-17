"""s46: first frames whose support would start at sample -1 (c - P in [-0.5, 0)). Hypotheses for the model:
 zero: x[-1] = 0 ; repeat: x[-1] = x[0] ; clip: segment 1 starts at sample 0 (frame start clipped), mean window as is;
 clipboth: start clipped and mean window clipped. Errors at Praat's lags, lags 4..M-2."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise

def raw_variant(x, sr, F, t, variant):
    P = sr / F; M = 2 * int(P // 2) - 2
    c = t * sr - 0.5; s = int(np.floor(c - P)); k = int(np.floor(c)); hp = int(np.floor(P))
    pad = 4
    xx = np.concatenate([np.zeros(pad) if variant != "repeat" else np.full(pad, x[0]), x])
    mlo, mhi = k - hp + 1, k + hp
    if variant == "clipboth": mlo = max(mlo, 0)
    m = xx[pad + mlo:pad + mhi + 1].mean() if variant != "zero_meanN" else xx[pad + mlo:pad + mhi + 1].sum() / (mhi - mlo + 1)
    if variant in ("clip", "clipboth"): s = max(s, 0)
    w = xx[pad + s:pad + s + M + M + 1] - m
    u = w[:M]; r = np.zeros(M + 1)
    for L in range(M + 1):
        v = w[L:L + M]; r[L] = np.dot(u, v) / np.sqrt(np.dot(u, u) * np.dot(v, v))
    return r, M

found = 0
for sr, F in ((16000, 100.0), (16000, 75.0), (8000, 93.0), (22050, 110.5), (11025, 77.0)):
    for ts in (0.0101, 0.00737):
        for n in range(int(0.07 * sr), int(0.07 * sr) + 400):
            dur = n / sr; nf = int(np.floor((dur - 2 / F) / ts)) + 1; t1 = 0.5 * dur - 0.5 * (nf - 1) * ts
            if not (-0.5 <= t1 * sr - 0.5 - sr / F < -0.02): continue
            x = lp_noise(n, sr, sr / 3, 11) + 0.2
            fr = frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400))
            t = fr[0][0]
            line = f"sr {sr} F {F} ts {ts} n {n} c-P {t*sr-0.5-sr/F:+.3f}:"
            for variant in ("zero", "repeat", "clip", "clipboth"):
                r, M = raw_variant(x, sr, F, t, variant)
                e = [abs(s - interp_rule(r, sr / f, M, 70)) for f, s in fr[0][2] if f > 0 and 4 <= sr / f < M - 1]
                line += f" {variant} {max(e):.1e}"
            print(line); found += 1
            break
print("cases", found)
