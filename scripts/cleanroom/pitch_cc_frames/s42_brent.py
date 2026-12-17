"""s42: can Praat's exact lag (not just the true maximiser) be reproduced? Praat's lag differs from the true
arg max by up to ~3e-6 (flat peaks: 9e-4), which looks like a finite-tolerance 1-D optimiser. Try the textbook
Brent minimiser (Numerical Recipes 'brent', written from the book's description) on -interp with bracket
(L-1, start, L+1), start = L or parabola vertex, several tolerances; also golden section. Report max |dlag|."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise

def nr_brent(f, ax, bx, cx, tol, itmax=100, zeps=1e-10):
    CGOLD = 0.3819660
    a = min(ax, cx); b = max(ax, cx); x = w = v = bx; fw = fv = fx = f(x); e = 0.0; d = 0.0
    for it in range(itmax):
        xm = 0.5 * (a + b); tol1 = tol * abs(x) + zeps; tol2 = 2 * tol1
        if abs(x - xm) <= tol2 - 0.5 * (b - a): return x, fx
        if abs(e) > tol1:
            r = (x - w) * (fx - fv); q = (x - v) * (fx - fw); p = (x - v) * q - (x - w) * r
            q = 2 * (q - r)
            if q > 0: p = -p
            q = abs(q); etemp = e; e = d
            if abs(p) >= abs(0.5 * q * etemp) or p <= q * (a - x) or p >= q * (b - x):
                e = (a - x) if x >= xm else (b - x); d = CGOLD * e
            else:
                d = p / q; u = x + d
                if u - a < tol2 or b - u < tol2: d = tol1 if xm - x >= 0 else -tol1
        else:
            e = (a - x) if x >= xm else (b - x); d = CGOLD * e
        u = x + d if abs(d) >= tol1 else x + (tol1 if d >= 0 else -tol1)
        fu = f(u)
        if fu <= fx:
            if u >= x: a = x
            else: b = x
            v, w, x = w, x, u; fv, fw, fx = fw, fx, fu
        else:
            if u < x: a = u
            else: b = u
            if fu <= fw or w == x: v, w = w, u; fv, fw = fw, fu
            elif fu <= fv or v == x or v == w: v = u; fv = fu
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
    for start in ("L", "vertex"):
        for tol in (1e-10, 1e-9, 3e-9, 1e-8, 1.4901161193847656e-08, 3e-8, 1e-7, 1e-6):
            dl = []; exact = 0
            for r, L, v, plag, pf, ps in items:
                g = lambda u: -interp_fast(r, u, 70)
                xx, fx = nr_brent(g, L - 1, L if start == "L" else v, L + 1, tol)
                dl.append(abs(xx - plag)); exact += (sr / xx == pf) or abs(xx - plag) < 1e-12
            print(f"   start {start} tol {tol:.3e}: max|dlag| {max(dl):.2e} median {np.median(dl):.2e} exact(<1e-12) {exact}/{len(items)}")
