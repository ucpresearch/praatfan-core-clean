"""s17: interpolation near the ends of the lag axis (very_accurate off). Variants:
  extent: raw r known for lags 0..Lmax with Lmax = M+k
  left : 'skip' terms with lag<0 | 'mirror' r(-k)=r(k) | 'shrink' depth to what fits on both sides
  right: 'skip' | 'shrink'
Residual = Praat strength - interp at Praat lag, split by zone (lag<70, mid, lag>Lmax-70)."""
import numpy as np, itertools
from common import *
from model import *
from s12_model_raw import lp_noise

def interp(r, tau, D, left, right, shrinkmode):
    nl = int(np.floor(tau)); nr = nl + 1; phil = tau - nl; phir = 1 - phil
    N = len(r)
    d = D
    if left == "shrink": d = min(d, nl + shrinkmode)       # shrinkmode: how many left points count as available
    if right == "shrink": d = min(d, N - nr + (shrinkmode - 1))
    if phil == 0: return r[nl]
    tot = 0.0
    for n in range(1, d + 1):
        for idx, phi in ((nl - n + 1, phil), (nr + n - 1, phir)):
            if idx < 0:
                if left == "mirror": idx = -idx
                else: continue
            if idx >= N: continue
            a = phi + n - 1
            tot += r[idx] * np.sinc(a) * (0.5 + 0.5 * np.cos(np.pi * a / (phi + d)))
    return tot

if __name__ == "__main__":
    sr = 16000; n = 4000; F = 75.0
    x = lp_noise(n, sr, 9000, 5)
    fr = frames(pitch_cc(x, sr, F, 7900, time_step=0.0101, maxc=80))
    P = sr / F; M = 2 * int(P // 2) - 2
    print("P", P, "M", M, "max candidate lag seen", max(sr / f for t, i, c in fr for f, s in c if f > 0), "min", min(sr / f for t, i, c in fr for f, s in c if f > 0))
    res = []
    for k, left, right, sm in itertools.product((-2, -1, 0, 1, 2, 3, 99), ("skip", "mirror", "shrink"), ("skip", "shrink"), (0, 1, 2)):
        if "shrink" not in (left, right) and sm != 1: continue
        z = {"lo": [], "mid": [], "hi": []}
        for t, inten, cands in fr[2:-2]:
            r = raw_r(x, sr, F, t, Lmax=M + k)
            for f, s in cands:
                if f <= 0: continue
                tau = sr / f
                if tau >= len(r) - 1: z["hi"].append(9.0); continue
                zone = "lo" if tau < 71 else ("hi" if tau > M - 75 else "mid")
                z[zone].append(s - interp(r, tau, 70, left, right, sm))
        res.append((max(np.max(np.abs(z["lo"])), np.max(np.abs(z["hi"]))), f"Lmax=M{k:+} left={left} right={right} shrinkmode={sm}: " + " ".join(f"{q} n={len(v)} max|err|={np.max(np.abs(v)):.1e}" for q, v in z.items())))
    res.sort()
    for r in res[:14]: print(r[1])
