"""s93: the interpolation depth, with every integer scored (no chosen grid).

s13 and s26 scored a hand-picked list of depths. Here the depth cap D of the
rule depth = min(D, M - floor(lag)) is scanned over every integer from 1 to
1500. The pitch floor is 10 Hz at 16 kHz, so M = 1598, and only candidates
with floor(lag) <= 90 are used: for them M - floor(lag) > 1500, so the cap is
the only thing that varies. Three groups: "very accurate" on; off with a
first-pass lag of at least 4 samples; off with a first-pass lag below 3.

Prints, per group, the best depth, the error there, and the errors at the
depths around it and at the next-best depths that are not its neighbors.
"""
import numpy as np
from common import *
from model import raw_r
from s12_model_raw import lp_noise

sr = 16000; F = 10.0
P = sr / F; M = 2 * int(P // 2) - 2
DEPTHS = np.arange(1, 1501)

def all_depths(r, tau):
    """Windowed sinc of every depth in DEPTHS at lag tau (mirror at lag 0)."""
    nl = int(np.floor(tau)); pl = tau - nl; pr = 1 - pl
    n = np.arange(1, DEPTHS[-1] + 1)
    left = r[np.abs(nl - n + 1)]; right = r[nl + n]
    al = pl + n - 1; ar = pr + n - 1
    out = np.empty(len(DEPTHS))
    for j, d in enumerate(DEPTHS):
        wl = np.sinc(al[:d]) * (0.5 + 0.5 * np.cos(np.pi * al[:d] / (pl + d)))
        wr = np.sinc(ar[:d]) * (0.5 + 0.5 * np.cos(np.pi * ar[:d] / (pr + d)))
        out[j] = left[:d] @ wl + right[:d] @ wr
    return out

groups = {"very accurate": [], "standard, first-pass lag >= 4": [], "standard, first-pass lag < 3": []}
for seed, cutoff in ((5, 7900), (6, 3000), (7, 7900)):
    x = lp_noise(int(0.9 * sr), sr, cutoff, seed)
    for va in (True, False):
        fr = frames(pitch_cc(x, sr, F, 7990, time_step=0.05, maxc=100, va=va))
        for t, inten, cands in fr[2:-2:3]:
            r = raw_r(x, sr, F, t, Lmax=M)
            for f, s in cands:
                if f <= 0 or s >= 1: continue
                tau = sr / f
                if not 2 <= int(tau) <= 90: continue
                key = "very accurate" if va else ("standard, first-pass lag >= 4" if tau >= 4.5 else "standard, first-pass lag < 3" if tau < 2.9 else None)
                if key and len(groups[key]) < 40: groups[key].append(np.abs(all_depths(r, tau) - s))
print(f"sample rate {sr}, pitch floor {F}, M = {M}; every integer depth 1..{DEPTHS[-1]} scored")
for key, errs in groups.items():
    e = np.max(np.array(errs), axis=0); best = int(np.argmin(e)); d = DEPTHS[best]
    order = [int(i) for i in np.argsort(e) if abs(int(i) - best) > 2][:3]
    print(f"{key}: {len(errs)} candidates")
    print(f"   best depth {d}: max |strength - Praat| {e[best]:.1e}")
    print("   around it: " + ", ".join(f"{DEPTHS[i]}: {e[i]:.1e}" for i in range(max(0, best - 2), min(len(e), best + 3))))
    print("   next best elsewhere: " + ", ".join(f"{DEPTHS[i]}: {e[i]:.1e}" for i in order))
    print(f"   depths within 10x of the best error: {int(np.sum(e <= 10 * e[best]))}")
