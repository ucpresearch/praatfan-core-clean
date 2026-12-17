"""s59: Harmonicity (cc), ppw > 1: separate the raw-lag extent used by the interpolation (Nraw) from the candidate
range (peaks at L <= Lc). mean = 'P' or 'hw'. max |r_h - model| over frames, signal as s56."""
import numpy as np, itertools
from common import *
from model import interp_rule
from scipy.optimize import minimize_scalar
def hnr(x, sr, ts, F, sil, ppw):
    h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, sil, ppw)
    return np.array([call(h, "Get time from frame number", i + 1) for i in range(h.values.shape[1])]), h.values[0].copy()
def best_strength(x, sr, F, t, ppw, mean, Nraw, Lc, D=700, depthcap=None):
    P = sr / F; dx = 1 / sr; x1 = 0.5 / sr; half = 0.5 * (ppw + 1) / F
    k = int(np.floor((t - x1) / dx)); start = int(np.floor((t - half - x1) / dx)); M = 2 * int(ppw * P // 2) - 2
    q = int(np.floor(P)) if mean == "P" else int(np.floor(half * sr))
    m = x[k - q + 1:k + q + 1].mean()
    xx = np.concatenate([x, np.zeros(2 * M)])
    w = xx[start:start + M + Nraw] - m
    u = w[:M]; eu = np.dot(u, u); cs = np.cumsum(np.concatenate([[0], w * w]))
    r = np.array([np.dot(u, w[L:L + M]) / np.sqrt(eu * (cs[L + M] - cs[L])) for L in range(Nraw + 1)])
    best = 0
    for L in range(2, min(Lc, Nraw - 1) + 1):
        if r[L] > r[L - 1] and r[L] >= r[L + 1] and r[L] > best - 0.05:
            o = minimize_scalar(lambda z: -interp_rule(r, z, depthcap or Nraw, D), bounds=(L - 1, L + 1), method="bounded", options=dict(xatol=1e-11))
            best = max(best, -o.fun)
    return best
if __name__ == "__main__":
    rng = np.random.default_rng(3)
    for sr, F in ((16000, 75.0), (8000, 77.0)):
        P = sr / F
        for ppw in (2.0, 3.0, 1.37):
            n = int(sr * (0.06 + (ppw + 1) / F)); tt = np.arange(n) / sr
            x = sum(np.sin(2 * np.pi * h * (F / 0.55) * tt * (1 + 0.02 * tt) + h) / h for h in range(1, 6)) * 0.1 + 0.03 * rng.standard_normal(n) + 0.1
            t, v = hnr(x, sr, 0.0101, F, 0.0, ppw); rh = 1 / (1 + 10 ** (-v / 10))
            M = 2 * int(ppw * P // 2) - 2; hw = (ppw + 1) / 2 * P
            res = []
            for mean, (nm, Nraw), D in itertools.product(("P", "hw"), (("floor(P)+1", int(P) + 1), ("frame-M", int(2 * hw) - M), ("M", M), ("M/2", M // 2), ("1.5P", int(1.5 * P)), ("2P", int(2 * P))), (700, 70)):
                e = max(abs(best_strength(x, sr, F, ti, ppw, mean, Nraw, int(P), D) - ri) for ti, ri in zip(t[1:-1], rh[1:-1]))
                res.append((e, mean, nm, D))
            res.sort()
            print(f"sr {sr} F {F} ppw {ppw}: " + "; ".join(f"{e:.1e} mean={m_} Nraw={nm} D={D}" for e, m_, nm, D in res[:4]))
