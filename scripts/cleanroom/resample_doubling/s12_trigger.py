"""When does the special path trigger?  Detector: max|Praat - general model| > 1e-6 (noise, prec 50; also prec 2).
Part A: mechanically generated ratios.  Part B: ulp neighbourhood of doubling, candidate floating-point predicates."""
import numpy as np, itertools, fractions
from common import *
rng = np.random.default_rng(7)
def special(old, new, n=37, prec=50):
    x = rng.standard_normal(n)
    y, pos, *_ = praat(x, old, new, prec)
    return np.max(np.abs(interp(x, pos, prec) - y)) > 1e-6, len(y)
print("PART A: ratio p/q for 1<=q<=8, q<p<=8q (all upsampling fractions), several old rates, n in (37,64,1000), prec in (2,50)")
olds = [8000.0, 5500.0, 11025.0, 44100.0, 1000.0, 7.0, 0.5, 12345.678, 1e-3, 3e6]
trig = {}
for q in range(1, 9):
    for p in range(q+1, 8*q+1):
        fr = fractions.Fraction(p, q)
        if fr in trig: continue
        hits = 0; tot = 0
        for old in olds:
            for n in (37, 64, 1000):
                for prec in (2, 50):
                    s, _ = special(old, old*p/q, n, prec); hits += s; tot += 1
        trig[fr] = (hits, tot)
print(" ratios tested:", len(trig), " ratios with any trigger:", {str(k): v for k, v in trig.items() if v[0]})
print("PART A2: random non-special ratios in (1,8): 300 random (old,new) pairs, triggers:",
      sum(special(o, o*r)[0] for o, r in zip(rng.uniform(100, 1e5, 300), rng.uniform(1.0001, 8, 300))))
print("PART A3: n dependence at exact doubling, n=2..300 all trigger?", all(special(8000, 16000, n)[0] for n in range(2, 300)),
      " prec in 2,3,10,50,200,1000:", [special(8000, 16000, 37, p)[0] for p in (2, 3, 10, 50, 200, 1000)])
print("PART B: ulp neighbourhood.  2000 random old (float), new = 2*old shifted by u ulps")
preds = {
 "new == 2*old":            lambda o, nw, dx: nw == 2*o,
 "new*dx == 2":             lambda o, nw, dx: nw*dx == 2,
 "new/old == 2":            lambda o, nw, dx: nw/o == 2,
 "new/(1/dx) == 2":         lambda o, nw, dx: nw/(1/dx) == 2,
 "new == 2*(1/dx)":         lambda o, nw, dx: nw == 2*(1/dx),
 "dx/(1/new) == 2":         lambda o, nw, dx: dx/(1/nw) == 2,
 "1/new == dx/2":           lambda o, nw, dx: 1/nw == dx/2,
 "old/new == 0.5":          lambda o, nw, dx: o/nw == 0.5,
 "(1/dx)/new == 0.5":       lambda o, nw, dx: (1/dx)/nw == 0.5,
 "1/(new*dx) == 0.5":       lambda o, nw, dx: 1/(nw*dx) == 0.5,
 "fabs(new*dx-2) < 1e-6":   lambda o, nw, dx: abs(nw*dx-2) < 1e-6,
 "round(new*dx*1e6)==2e6 (loose)": lambda o, nw, dx: abs(nw*dx-2) < 1e-12,
}
score = {k: 0 for k in preds}; total = 0; ntrig = {}
olds = np.concatenate([rng.uniform(1, 1e5, 1500), rng.integers(1, 100000, 300).astype(float), 1/rng.integers(1, 1000, 200)])
for old in olds:
    s0 = parselmouth.Sound(np.zeros(4), float(old)); dx = s0.dx
    for u in (-3, -2, -1, 0, 1, 2, 3):
        nw = 2*old
        for _ in range(abs(u)): nw = np.nextafter(nw, np.inf if u > 0 else -np.inf)
        t, _ = special(old, nw); total += 1; ntrig[u] = ntrig.get(u, 0) + t
        for k, f in preds.items(): score[k] += (bool(f(old, nw, dx)) == t)
print(" triggers by ulp offset:", ntrig, "of", len(olds), "each")
for k, v in sorted(score.items(), key=lambda t: -t[1]): print("  %-34s agrees %d / %d" % (k, v, total))
print("PART C: wider neighbourhood: new = 2*old*(1+eps):", {eps: sum(special(o, 2*o*(1+eps))[0] for o in olds[:200]) for eps in (1e-15, 1e-13, 1e-11, 1e-9, 1e-7, 1e-5, -1e-15, -1e-13, -1e-9, -1e-5)}, "of 200")
