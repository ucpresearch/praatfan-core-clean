"""s95: the last lag with a computed correlation in Harmonicity (cc), from generated formulas.

s70 found that r is zero beyond some lag Lr, and tried Lr = floor(P) + a few
offsets; the formula used afterwards was not scored against alternatives.
Here, for each of many (sample rate, floor, periods per window) settings, the
set of Lr values that reproduce Praat (max error below 1e-9 over the frames)
is measured by trying every Lr from floor(P) - 4 to floor(P) + 6. Then every
formula of a generated family is counted: in how many settings does its value
lie in the measured set. The family: g((A + a) / B) + b with g in floor, ceil,
round-half-up; A in P, M, the window in samples; B in 1, periods, periods + 1;
a in -2..2; b in -3..3 (those that make sense), with and without a cap at M.
"""
import itertools, numpy as np
from common import *
from s70_hnr_zero_r import hnr, best_h3

rng = np.random.default_rng(11)
settings = [(sr, F, w) for sr in (8000, 11025, 16000) for F in (75.0, 77.0, 93.0, 110.0) for w in (1.0, 1.37, 2.0, 2.5, 3.0, 4.5)]
measured = []
for sr, F, w in settings:
    P = sr / F; M = 2 * int(w * P // 2) - 2
    n = int(sr * (0.05 + (w + 1) / F)); tt = np.arange(n) / sr
    x = sum(np.sin(2 * np.pi * h * (F / 0.55) * tt * (1 + 0.02 * tt) + h) / h for h in range(1, 6)) * 0.1 + 0.03 * rng.standard_normal(n) + 0.1
    t, v = hnr(x, sr, 0.0101, F, 0.0, w); rh = 1 / (1 + 10 ** (-v / 10))
    ok = set()
    for Lr in range(int(P) - 4, int(P) + 7):
        if Lr > M: continue
        e = max(abs(best_h3(x, sr, F, ti, w, Lr, M, int(P)) - ri) for ti, ri in zip(t[1:-1], rh[1:-1]))
        if e < 1e-9: ok.add(Lr)
    measured.append((sr, F, w, P, M, ok))
usable = [m for m in measured if m[5]]
print(f"{len(settings)} settings; {len(usable)} have at least one Lr that reproduces Praat")
print("number of fitting Lr values per setting:", sorted(len(m[5]) for m in usable))

G = {"floor": np.floor, "ceil": np.ceil, "round": lambda z: np.floor(z + 0.5)}
A = {"P": lambda P, M, w: P, "M": lambda P, M, w: M, "w*P": lambda P, M, w: w * P, "(w+1)*P": lambda P, M, w: (w + 1) * P}
B = {"1": lambda w: 1.0, "w": lambda w: w, "(w+1)": lambda w: w + 1}
scores = []
for (gn, g), (an, af), (bn, bf), a, b, cap in itertools.product(G.items(), A.items(), B.items(), range(-2, 3), range(-3, 4), (False, True)):
    if an in ("w*P", "(w+1)*P") and bn == "1": continue      # far too long
    hits = 0
    for sr, F, w, P, M, ok in usable:
        val = int(g((af(P, M, w) + a) / bf(w)) + b)
        if cap: val = min(val, M)
        hits += val in ok
    scores.append((hits, f"{'min(M, ' if cap else ''}{gn}(({an}{a:+d}) / {bn}){b:+d}{')' if cap else ''}"))
scores.sort(key=lambda q: -q[0])
print(f"{len(scores)} formulas scored; fitting all {len(usable)} settings: {sum(1 for h, _ in scores if h == len(usable))}")
for h, name in scores[:14]: print(f"   {h}/{len(usable)}  {name}")
