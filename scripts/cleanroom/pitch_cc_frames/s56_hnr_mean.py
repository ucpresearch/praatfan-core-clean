"""s56: Harmonicity (cc), general ppw: mean-window hypotheses x Lmax hypotheses; max |r_h - strongest predicted|.
mean: 'hw' = k +- floor(half window) (s53), 'P' = k +- floor(P), 'seg1', 'span', 'none'."""
import numpy as np, itertools
from common import *
from model import *
def hnr(x, sr, ts, F, sil, ppw):
    h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, sil, ppw)
    return np.array([call(h, "Get time from frame number", i + 1) for i in range(h.values.shape[1])]), h.values[0].copy()
rng = np.random.default_rng(3)
tab = {}
for sr, F in ((16000, 75.0), (16000, 93.0), (22050, 110.5), (8000, 77.0)):
    P = sr / F
    for ppw in (1.0, 2.0, 3.0, 4.5, 1.37, 0.5):
        n = int(sr * (0.06 + (ppw + 1) / F)); tt = np.arange(n) / sr
        f0 = F / 0.55
        x = sum(np.sin(2 * np.pi * h * f0 * tt * (1 + 0.02 * tt) + h) / h for h in range(1, 6)) * 0.1 + 0.03 * rng.standard_normal(n) + 0.1
        t, v = hnr(x, sr, 0.0101, F, 0.0, ppw)
        M = 2 * int(ppw * P // 2) - 2
        for mean, (nm, Lmax) in itertools.product(("hw", "P", "seg1", "span", "none"), (("M", M), ("min(M,floor(P)+1)", min(M, int(P) + 1)), ("min(M,floor(P))", min(M, int(P))), ("min(M,2floor(P/2)-2)", min(M, 2 * int(P // 2) - 2)), ("min(M,floor(P)+3)", min(M, int(P) + 3)))):
            errs = []
            for ti, vi in zip(t[1:-1], v[1:-1]):
                cand, r = candidates_ppw(x, sr, F, ti, ppw, Lmax, mean=mean)
                s = max(c[1] for c in cand) if cand else 0.0
                errs.append(abs(s - (1 / (1 + 10 ** (-vi / 10)) if vi > -199 else 0.0)))
            tab.setdefault((mean, nm), {}).setdefault(ppw, []).append(max(errs))
print("rows: (mean, Lmax rule); columns: ppw -> max over 4 (sr,F) of max|dr|")
for key, d in sorted(tab.items(), key=lambda q: max(max(v) for v in q[1].values())):
    print(f"  {key}: " + " ".join(f"{ppw}:{max(v):.1e}" for ppw, v in d.items()))
