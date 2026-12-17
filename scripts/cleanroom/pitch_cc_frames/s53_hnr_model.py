"""s53: Harmonicity (cc) value vs the generalized model, r_h = 1/(1+10^(-h/10)) against the strongest
predicted candidate (very-accurate interpolation, ceiling Nyquist), for several ppw and candidate rules for the
largest raw lag Lmax. Signals: harmonic signal with period ~ 0.55 P (best peak far from the lag-axis ends)."""
import numpy as np
from common import *
from model import *
def hnr(x, sr, ts, F, sil, ppw):
    h = call(mk(x, sr), "To Harmonicity (cc)", ts, F, sil, ppw)
    return np.array([call(h, "Get time from frame number", i + 1) for i in range(h.values.shape[1])]), h.values[0].copy()
rng = np.random.default_rng(3)
for sr, F in ((16000, 75.0), (16000, 93.0), (22050, 110.5), (8000, 77.0)):
    P = sr / F
    for ppw in (1.0, 2.0, 3.0, 4.5, 1.37, 0.5):
        n = int(sr * (0.06 + (ppw + 1) / F)); tt = np.arange(n) / sr
        f0 = F / 0.55
        x = sum(np.sin(2 * np.pi * h * f0 * tt * (1 + 0.02 * tt) + h) / h for h in range(1, 6)) * 0.1 + 0.03 * rng.standard_normal(n) + 0.1
        t, v = hnr(x, sr, 0.0101, F, 0.0, ppw)
        line = f"sr {sr} F {F} ppw {ppw} frames {len(t)}:"
        for nm, Lmax in (("M", 2 * int(ppw * P // 2) - 2), ("floor(P)+1", int(P) + 1), ("min(M,floor(P)+1)", min(2 * int(ppw * P // 2) - 2, int(P) + 1)), ("2floor(P/2)-2", 2 * int(P // 2) - 2)):
            errs = []
            for ti, vi in zip(t[1:-1], v[1:-1]):
                try:
                    cand, r = candidates_ppw(x, sr, F, ti, ppw, Lmax)
                except Exception as e:
                    errs.append(np.nan); continue
                s = max(c[1] for c in cand) if cand else 0.0
                rh = 1 / (1 + 10 ** (-vi / 10)) if vi > -199 else 0.0
                errs.append(abs(s - rh))
            line += f" Lmax={nm}: max|dr| {np.nanmax(errs):.1e};"
        print(line)
