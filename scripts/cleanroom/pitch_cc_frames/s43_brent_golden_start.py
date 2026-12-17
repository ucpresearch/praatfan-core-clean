"""s43: s42 failed (0/426 exact) with the start at L or at the parabola vertex. scipy's bounded Brent agreed with
Praat to 3e-12 median (s16), and it starts at a + 0.381966*(b-a). Try the textbook Brent with that start
(Brent's 'localmin' form) and interval [L-1, L+1]; tolerances as before. Count exact agreement of the lag."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
from s42_brent import nr_brent

def localmin(f, a, b, eps, t, itmax=200):
    """Brent (1973) localmin as commonly described: tol = eps*|x| + t."""
    c = 0.3819660112501051
    x = w = v = a + c * (b - a); e = 0.0; d = 0.0
    fx = fw = fv = f(x)
    for it in range(itmax):
        m = 0.5 * (a + b); tol = eps * abs(x) + t; t2 = 2 * tol
        if abs(x - m) <= t2 - 0.5 * (b - a): break
        p = q = r = 0.0
        if abs(e) > tol:
            r = (x - w) * (fx - fv); q = (x - v) * (fx - fw); p = (x - v) * q - (x - w) * r
            q = 2 * (q - r)
            if q > 0: p = -p
            else: q = -q
            r = e; e = d
        if abs(p) < abs(0.5 * q * r) and p > q * (a - x) and p < q * (b - x):
            d = p / q; u = x + d
            if u - a < t2 or b - u < t2: d = tol if x < m else -tol
        else:
            e = (b if x < m else a) - x; d = c * e
        u = x + d if abs(d) >= tol else (x + tol if d > 0 else x - tol)
        fu = f(u)
        if fu <= fx:
            if u < x: b = x
            else: a = x
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
        else:
            if u < x: a = u
            else: b = u
            if fu <= fw or w == x: v, fv, w, fw = w, fw, u, fu
            elif fu <= fv or v == x or v == w: v, fv = u, fu
    return x, fx

if __name__ == "__main__":
    sr, F = 16000, 61.0; n = 3000
    P = sr / F; M = 2 * int(P // 2) - 2
    x = lp_noise(n, sr, sr, 5)
    items = []
    for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=0.0101, maxc=400))[1:-1]:
        pred, r = candidates(x, sr, F, t)
        pc = [(sr / f, f, s) for f, s in cands if f > 0]
        for lag, s, L, v in pred:
            if 75 < L < M - 75:
                hit = [q for q in pc if abs(q[0] - lag) < 1e-3]
                if hit: items.append((r, L, v, hit[0][0], hit[0][1], hit[0][2]))
    print("candidates", len(items))
    for eps, tt in ((1e-10, 1e-10), (1.4901161193847656e-08, 1e-10), (1e-10, 0.0), (1e-8, 1e-10), (1e-10, 1e-8), (1e-10, 1e-6), (3e-8, 1e-10), (1e-9, 1e-12), (1e-10, 1e-12),(1.4901161193847656e-08, 1e-12),(2.220446049250313e-16, 1e-10), (2.220446049250313e-16, 1e-8), (1.4901161193847656e-08, 1.4901161193847656e-08)):
        dl = []; exact = 0; ds = []
        for r, L, v, plag, pf, ps in items:
            g = lambda u: -interp_fast(r, u, 70)
            xx, fx = localmin(g, L - 1.0, L + 1.0, eps, tt)
            dl.append(abs(xx - plag)); exact += abs(xx - plag) < 1e-12; ds.append(abs(-fx - ps))
        print(f"   eps {eps:.3e} t {tt:.0e}: max|dlag| {max(dl):.2e} median {np.median(dl):.2e} lag equal(<1e-12) {exact}/{len(items)} max|ds| {max(ds):.1e}")
