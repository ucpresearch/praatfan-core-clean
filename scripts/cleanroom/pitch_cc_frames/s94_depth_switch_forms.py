"""s94: what decides between the two depths when "very accurate" is off.

s34 tested one predictor (the parabola vertex) against one printed value.
Here several predictors are scored on the same candidates, at four sample
rates, and the threshold is not assumed: for each predictor the script
reports whether a single cut separates the depth-70 from the depth-700
candidates, and the interval the cut must lie in. Candidates are classed by
which depth reproduces Praat's strength (s93). The simple fractions inside
the interval common to all sample rates are then listed by a search over
p/q with q <= 12, in samples and as a fraction of the sample rate.
"""
import numpy as np
from fractions import Fraction
from common import *
from model import raw_r, interp_fast

F = 100.0
def collect(sr, seed):
    P = sr / F; M = 2 * int(P // 2) - 2
    rng = np.random.default_rng(seed); n = int(0.19 * sr); rows = []
    for per in np.arange(2.6, 4.4, 0.003):
        x = 0.3 * np.sin(2 * np.pi * np.arange(n) / per) + 0.1 * rng.standard_normal(n)
        for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=0.0101, maxc=80))[2:5]:
            r = raw_r(x, sr, F, t, Lmax=M)
            for f, s in cands:
                if f <= 0 or s >= 1 or abs(sr / f - per) > 0.3: continue
                tau = sr / f
                Ls = [k for k in (int(np.floor(tau)), int(np.ceil(tau))) if r[k] > r[k - 1] and r[k] >= r[k + 1]]
                if not Ls: continue
                L = Ls[0]; y0, y1, y2 = r[L - 1], r[L], r[L + 1]
                e70 = abs(s - interp_fast(r, tau, 70)); e700 = abs(s - interp_fast(r, tau, min(700, M - int(tau))))
                if (e70 < 1e-12) == (e700 < 1e-12): continue
                rows.append((e700 < 1e-12, {
                    "integer lag of the raw maximum": float(L),
                    "parabola vertex through the raw maximum": L + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2),
                    "refined lag (Praat's result)": tau,
                    "centre of gravity of the three raw values": (y0 * (L - 1) + y1 * L + y2 * (L + 1)) / (y0 + y1 + y2),
                    "period of the sine in the signal": per,
                    "raw value at the maximum": y1,
                    "Praat's strength": s}))
    return rows

common = {}
for sr in (8000, 16000, 22050, 44100):
    rows = collect(sr, 1)
    deep = [r for d, r in rows if d]; shallow = [r for d, r in rows if not d]
    print(f"sample rate {sr}: {len(deep)} candidates at depth 700, {len(shallow)} at depth 70")
    for name in rows[0][1]:
        a = np.array([r[name] for r in deep]); b = np.array([r[name] for r in shallow])
        if a.max() < b.min():
            print(f"   {name}: separates; cut between {a.max():.5f} and {b.min():.5f}")
            if common.get(name, 0) is not None:
                lo, hi = common.get(name, (-np.inf, np.inf)); common[name] = (max(lo, a.max()), min(hi, b.min()))
        else:
            wrong = min(np.sum(a > c) + np.sum(b <= c) for c in np.concatenate([a, b]))
            print(f"   {name}: does not separate (best single cut misplaces {wrong})"); common[name] = None
for name, iv in common.items():
    if iv is None or iv[0] >= iv[1]: continue
    lo, hi = iv
    fr = sorted({Fraction(p, q) for q in range(1, 13) for p in range(1, 60) if lo < p / q < hi}, key=lambda f: (f.denominator, f.numerator))
    print(f"{name}: separates at every sample rate; common interval ({lo:.5f}, {hi:.5f}) samples")
    print("   fractions p/q, q <= 12, inside it: " + (", ".join(f"{f} = {float(f):.5f}" for f in fr) or "none"))
    inv = sorted({Fraction(p, q) for q in range(1, 13) for p in range(1, q) if 1 / hi < p / q < 1 / lo}, key=lambda f: (f.denominator, f.numerator))
    print(f"   as a frequency, between {1/hi:.5f} and {1/lo:.5f} of the sample rate; fractions inside: " + (", ".join(str(f) for f in inv) or "none"))
