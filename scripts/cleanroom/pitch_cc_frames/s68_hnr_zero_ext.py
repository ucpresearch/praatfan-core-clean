"""s68: Harmonicity (cc), ppw > 1, hypothesis H2: correlation buffer = x[start .. start+M+Lb-1] minus the mean over
k +- floor(P), ZERO beyond; raw r(L) for L = 0..Nraw (second segment runs into the zeros); candidates L <= Lc;
interpolation depth min(700, Nraw - floor(lag)). Grid over Lb, Nraw, Lc on harmonic+noise signals."""
import numpy as np, itertools
from common import *
from model import interp_rule
from scipy.optimize import minimize_scalar
def hnr(x, sr, ts, F, sil, ppw):
    h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, sil, ppw)
    return np.array([call(h, "Get time from frame number", i + 1) for i in range(h.values.shape[1])]), h.values[0].copy()
def best_strength(x, sr, F, t, ppw, Lb, Nraw, Lc):
    P = sr / F; dx = 1 / sr; x1 = 0.5 / sr; half = 0.5 * (ppw + 1) / F
    k = int(np.floor((t - x1) / dx)); start = int(np.floor((t - half - x1) / dx)); M = 2 * int(ppw * P // 2) - 2
    q = int(np.floor(P)); m = x[k - q + 1:k + q + 1].mean()
    w = np.zeros(M + Nraw + 2); seg = x[start:start + M + Lb] - m; w[:len(seg)] = seg
    u = w[:M]; eu = np.dot(u, u); cs = np.cumsum(np.concatenate([[0], w * w]))
    with np.errstate(all="ignore"):
        r = np.array([np.dot(u, w[L:L + M]) / np.sqrt(eu * (cs[L + M] - cs[L])) for L in range(Nraw + 1)])
    r = np.nan_to_num(r)
    best = 0
    for L in range(2, min(Lc, Nraw - 1) + 1):
        if r[L] > r[L - 1] and r[L] >= r[L + 1] and r[L] > best - 0.05:
            o = minimize_scalar(lambda z: -interp_rule(r, z, Nraw, 700), bounds=(L - 1, L + 1), method="bounded", options=dict(xatol=1e-11))
            best = max(best, -o.fun)
    return best
if __name__ == "__main__":
    rng = np.random.default_rng(3)
    for sr, F in ((16000, 75.0), (8000, 77.0), (16000, 93.0)):
        P = sr / F
        for ppw in (2.0, 3.0, 1.37):
            n = int(sr * (0.06 + (ppw + 1) / F)); tt = np.arange(n) / sr
            x = sum(np.sin(2 * np.pi * h * (F / 0.55) * tt * (1 + 0.02 * tt) + h) / h for h in range(1, 6)) * 0.1 + 0.03 * rng.standard_normal(n) + 0.1
            t, v = hnr(x, sr, 0.0101, F, 0.0, ppw); rh = 1 / (1 + 10 ** (-v / 10))
            M = 2 * int(ppw * P // 2) - 2
            res = []
            for dLb, dN in itertools.product((-1, 0, 1, 2, 3, 4), (-2, -1, 0, 1, 2, 3, 4)):
                Lb = int(P) + dLb; Nraw = M + dN
                e = max(abs(best_strength(x, sr, F, ti, ppw, Lb, Nraw, int(P)) - ri) for ti, ri in zip(t[1:-1], rh[1:-1]))
                res.append((e, f"Lb=floor(P){dLb:+d}", f"Nraw=M{dN:+d}"))
            res.sort()
            print(f"sr {sr} F {F} ppw {ppw} P {P:.2f} M {M}: " + "; ".join(f"{e:.1e} {a} {b}" for e, a, b in res[:4]))
