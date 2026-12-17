"""s66: ppw = 2, 3: analytic impulse configurations; grid over the raw-lag extent Nraw (interpolation depth is
min(700, Nraw - floor(lag))) and mean-window variants; report combos reproducing ALL configurations."""
import numpy as np, itertools
from common import *
from model import interp_rule
from scipy.optimize import minimize_scalar
sr = 16000; F = 75.0; ts = 0.0101; P = sr / F; i = 2
def model(x, t, ppw, meanwin, Nraw, L0):
    dx = 1 / sr; x1 = 0.5 / sr; half = 0.5 * (ppw + 1) / F
    k = int(np.floor((t - x1) / dx)); start = int(np.floor((t - half - x1) / dx)); M = 2 * int(ppw * P // 2) - 2
    a, b = meanwin(k, start, M, Nraw)
    m = x[a:b + 1].mean() if b >= a else 0.0
    xx = np.concatenate([x, np.zeros(3 * M)])
    w = xx[start:start + M + Nraw] - m
    u = w[:M]; eu = np.dot(u, u); cs = np.cumsum(np.concatenate([[0], w * w]))
    r = np.array([np.dot(u, w[L:L + M]) / np.sqrt(eu * (cs[L + M] - cs[L])) for L in range(Nraw + 1)])
    o = minimize_scalar(lambda z: -interp_rule(r, z, Nraw, 700), bounds=(L0 - 1, L0 + 1), method="bounded", options=dict(xatol=1e-11))
    return -o.fun
q = int(P)
means = {"k+-floor(P)": lambda k, s, M, N: (k - q + 1, k + q), "none": lambda k, s, M, N: (0, -1),
         "start..k+floor(P)": lambda k, s, M, N: (s, k + q), "start..start+M+N-1": lambda k, s, M, N: (s, s + M + N - 1),
         "start..start+M-1": lambda k, s, M, N: (s, s + M - 1)}
for ppw in (2.0, 3.0):
    n = int(sr * (0.05 + (ppw + 1) / F)); hw = (ppw + 1) / 2 * P; M = 2 * int(ppw * P // 2) - 2
    def praat(y):
        h = call(mk(y, sr), "To Harmonicity (cc)", ts, F, 0.0, ppw); v = h.values[0][i]
        return call(h, "Get time from frame number", i + 1), (1 / (1 + 10 ** (-v / 10)) if v > -199 else 0.0)
    t, _ = praat(np.zeros(n) + 1e-9); k = int(np.floor(t * sr - 0.5))
    cfgs = [({k - 30: 1.0, k + 30: 1.0}, 60), ({k - 60: 1.0, k + 40: 1.0}, 100), ({k - 100: 1.0, k + 50: 0.7}, 150), ({k - 20: 1.0, k + 21: 1.0}, 41)]
    obs = []
    for d, L0 in cfgs:
        x = np.zeros(n)
        for b, v in d.items(): x[b] = v
        obs.append((x, L0, praat(x)[1]))
    res = []
    for nm, mw in means.items():
        for Nraw in list(range(206, 222)) + list(range(222, 3 * M, 7)) + [M - 1, M, M + 1, int(2 * hw) - M, int(2 * hw) - M + 1]:
            e = max(abs(model(x, t, ppw, mw, Nraw, L0) - r) for x, L0, r in obs)
            res.append((e, nm, Nraw))
    res.sort()
    print(f"ppw {ppw} M {M} floor(P) {q}: best:", [(f"{e:.1e}", nm, N) for e, nm, N in res[:6]])
    print("    praat values:", [f"{r:.9f}" for _, _, r in obs])
