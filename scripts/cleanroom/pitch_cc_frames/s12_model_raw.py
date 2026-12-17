"""s12: first full model of raw r(L) (integer lags, no refinement) vs Praat candidates on low-passed noise
with a DC offset. For each Praat candidate, compare its strength with model r at the nearest integer lag
and with a 3-point parabola through the model's r. Mean-window hypotheses are compared."""
import numpy as np, itertools
from common import *

def lp_noise(n, sr, fc, seed):
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.standard_normal(n)); f = np.fft.rfftfreq(n, 1 / sr); X[f > fc] = 0
    x = np.fft.irfft(X, n); return x / np.abs(x).max() * 0.5

def model_r(x, sr, F, t, mean_lo_off=0, mean_hi_off=0, div_off=0, Moff=0):
    P = sr / F; c = t * sr - 0.5
    s = int(np.floor(c - P)); e = int(np.floor(c) + np.floor(P))
    w = x[s:e + 1].astype(float)
    mseg = x[s + mean_lo_off:e + 1 + mean_hi_off]
    m = mseg.sum() / (len(mseg) + div_off)
    w = w - m
    M = 2 * int(np.floor(P / 2)) - 2 + Moff
    r = np.zeros(M + 1)
    u = w[:M]; eu = np.dot(u, u)
    for L in range(M + 1):
        if L + M > len(w): r[L] = np.nan; continue
        v = w[L:L + M]
        r[L] = np.dot(u, v) / np.sqrt(eu * np.dot(v, v))
    return r

if __name__ == "__main__":
    sr = 16000; n = 2000
    for F in (75.0, 93.0):
        for dc in (0.0, 0.3):
            x = lp_noise(n, sr, 1500, 3) + dc
            fr = frames(pitch_cc(x, sr, F, 2000, time_step=0.0101, maxc=30))
            for (a, b, d) in itertools.product((0, 1), (0, -1, 1), (0, -1, 1)):
                errs = []; errp = []
                for t, inten, cands in fr[1:-1]:
                    r = model_r(x, sr, F, t, a, b, d)
                    for f, s in cands:
                        if f <= 0: continue
                        L = int(round(sr / f))
                        if L < 2 or L >= len(r) - 1: continue
                        errs.append(s - r[L])
                        y0, y1, y2 = r[L - 1], r[L], r[L + 1]
                        den = y0 - 2 * y1 + y2
                        errp.append(s - (y1 - 0.125 * (y2 - y0) ** 2 / den) if den != 0 else np.nan)
                errs = np.array(errs); errp = np.array(errp)
                print(f"F {F} dc {dc} mean[lo+{a}, hi{b:+}] div{d:+}: ncand {len(errs)} raw max|d| {np.abs(errs).max():.2e} med {np.median(np.abs(errs)):.2e}  parabola max {np.nanmax(np.abs(errp)):.2e} med {np.nanmedian(np.abs(errp)):.2e}")
