"""s58: Harmonicity (cc), ppw = 2 and 3: brute-force the mean window [k+a, k+b] (a, b in samples relative to
k = floor(c)) that minimises max |r_h - model| over frames. Coarse grid, then fine around the best."""
import numpy as np, itertools
from common import *
from model import interp_rule
from scipy.optimize import minimize_scalar
def hnr(x, sr, ts, F, sil, ppw):
    h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, sil, ppw)
    return np.array([call(h, "Get time from frame number", i + 1) for i in range(h.values.shape[1])]), h.values[0].copy()
def best_strength(x, sr, F, t, ppw, a, b, Lmax):
    P = sr / F; dx = 1 / sr; x1 = 0.5 / sr; half = 0.5 * (ppw + 1) / F
    k = int(np.floor((t - x1) / dx)); start = int(np.floor((t - half - x1) / dx)); M = 2 * int(ppw * P // 2) - 2
    m = x[k + a:k + b + 1].mean()
    w = x[start:start + M + Lmax] - m
    u = w[:M]; eu = np.dot(u, u)
    cs = np.cumsum(np.concatenate([[0], w * w]))
    r = np.array([np.dot(u, w[L:L + M]) / np.sqrt(eu * (cs[L + M] - cs[L])) for L in range(Lmax + 1)])
    L = int(np.argmax(r[2:-1])) + 2
    o = minimize_scalar(lambda q: -interp_rule(r, q, Lmax, 700), bounds=(L - 1, L + 1), method="bounded", options=dict(xatol=1e-11))
    return -o.fun
sr, F = 16000, 75.0; P = sr / F; rng = np.random.default_rng(3)
for ppw in (2.0, 3.0):
    n = int(sr * (0.06 + (ppw + 1) / F)); tt = np.arange(n) / sr
    x = sum(np.sin(2 * np.pi * h * (F / 0.55) * tt * (1 + 0.02 * tt) + h) / h for h in range(1, 6)) * 0.1 + 0.03 * rng.standard_normal(n) + 0.1
    t, v = hnr(x, sr, 0.0101, F, 0.0, ppw); rh = 1 / (1 + 10 ** (-v / 10))
    hw = (ppw + 1) / 2 * P; Lmax = int(P) + 1
    def score(a, b): return max(abs(best_strength(x, sr, F, ti, ppw, a, b, Lmax) - ri) for ti, ri in zip(t[1:-1], rh[1:-1]))
    grid = [(score(a, b), a, b) for a in range(-int(hw), 0, 16) for b in range(8, int(hw) + 1, 16)]
    grid.sort(); print(f"ppw {ppw} hw {hw:.1f} P {P:.1f} coarse best:", [(f"{e:.1e}", a, b) for e, a, b in grid[:4]])
    e0, a0, b0 = grid[0]
    fine = sorted((score(a, b), a, b) for a in range(a0 - 16, a0 + 17) for b in range(b0 - 16, b0 + 17) if a < 0 < b)
    print("   fine best:", [(f"{e:.1e}", a, b) for e, a, b in fine[:5]])
