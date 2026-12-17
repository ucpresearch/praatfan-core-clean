"""s83: with h = (exp(-12 ph^2) - exp(-12))/(1 - exp(-12)), ph = (i - (N-1)/2)/((N+1)/2) (interior exact, s82):
residual per probe offset; then for probes touching each end, fit the true weight of the outermost samples:
scan a factor g on the assumed weight of sample 0 (or N-1) and of sample 1 (N-2) to zero the residual."""
import numpy as np
from scipy.optimize import minimize_scalar, minimize
from common import *
from s82_formant_window import fmt_frame, window
K = 24; rng = np.random.default_rng(4)
for sr, wl, ts in ((11000, 0.025, 0.0101), (11000, 0.0251, 0.00737), (10000, 0.02013, 0.0101)):
    W = wl * sr; N = 2 * int(np.floor(W)); n = int(sr * (2 * wl + 0.05)); i = 2
    t, _ = fmt_frame(rng.standard_normal(n), sr, ts, wl, i)
    c = t * sr - 0.5; first = int(np.ceil(c)) - int(np.floor(W))
    probe = rng.standard_normal(K); j0 = N // 2 - K // 2
    h = window(N, 12, "(N+1)/2", True)
    def resid(o, hh):
        x1 = np.zeros(n); x1[first + o:first + o + K] = probe
        x2 = np.zeros(n); x2[first + j0:first + j0 + K] = probe * hh[o:o + K] / h[j0:j0 + K]
        d = fmt_frame(x1, sr, ts, wl, i)[1] - fmt_frame(x2, sr, ts, wl, i)[1]
        return float(np.nanmax(np.abs(d)))
    line = f"sr {sr} wl {wl} N {N} c {c:.3f} first {first}: residual by offset: " + " ".join(f"{o}:{resid(o, h):.1e}" for o in (0, 1, 2, 3, 5, 10, 40, 120, N - K - 5, N - K - 2, N - K - 1, N - K))
    print(line)
    for end, o, idx in (("first sample", 0, 0), ("last sample", N - K, N - 1)):
        def f(g):
            hh = h.copy(); hh[idx] *= g; return resid(o, hh)
        gs = np.concatenate([np.linspace(0, 2, 41), np.linspace(2, 60, 59)])
        vals = [f(g) for g in gs]; g0 = gs[int(np.argmin(vals))]
        o_ = minimize_scalar(f, bounds=(max(0, g0 - 0.1), g0 + 1.0 if g0 >= 2 else g0 + 0.1), method="bounded", options=dict(xatol=1e-10))
        print(f"    {end}: assumed weight {h[idx]:.6e}; best factor g = {o_.x:.6f} (residual {o_.fun:.1e}; residual at g=1 {f(1.0):.1e}, at g=0 {f(0.0):.1e}) -> implied weight {h[idx]*o_.x:.6e}")
