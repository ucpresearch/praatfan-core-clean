"""s84: is Formant (burg) scale-invariant? Probe at the window centre, amplitude scaled by 10^k.
(s83 failed at the window edges, where the windowed probe is ~1e-6 of the centre amplitude.)
Then repeat the s83 edge residuals with the edge probe multiplied by 1/h (so the windowed amplitude is O(1))."""
import numpy as np
from common import *
from s82_formant_window import fmt_frame, window
K = 24; rng = np.random.default_rng(4)
sr, wl, ts = 11000, 0.0251, 0.00737
W = wl * sr; N = 2 * int(np.floor(W)); n = int(sr * (2 * wl + 0.05)); i = 2
t, _ = fmt_frame(rng.standard_normal(n), sr, ts, wl, i); c = t * sr - 0.5; first = int(np.ceil(c)) - int(np.floor(W))
probe = rng.standard_normal(K); j0 = N // 2 - K // 2
x = np.zeros(n); x[first + j0:first + j0 + K] = probe
ref = fmt_frame(x, sr, ts, wl, i)[1]
print("scale invariance at the centre: max |dHz| vs amplitude 1:", {f"1e{k}": float(np.nanmax(np.abs(fmt_frame(x * 10.0 ** k, sr, ts, wl, i)[1] - ref))) for k in (-12, -9, -6, -5, -4, -3, -2, 2, 4, 6)})
for sr, wl, ts in ((11000, 0.025, 0.0101), (11000, 0.0251, 0.00737), (10000, 0.02013, 0.0101), (8000, 0.0133, 0.00737)):
    W = wl * sr; N = 2 * int(np.floor(W)); n = int(sr * (2 * wl + 0.05)); i = 2
    t, _ = fmt_frame(rng.standard_normal(n), sr, ts, wl, i); c = t * sr - 0.5; first = int(np.ceil(c)) - int(np.floor(W))
    probe = rng.standard_normal(K); j0 = N // 2 - K // 2
    res = {}
    for name, (alpha, Dk, edge) in {"alpha 12, D=(N+1)/2, edge subtracted": (12, "(N+1)/2", True), "alpha 12, D=N/2, edge subtracted": (12, "N/2", True),
                                    "alpha 12, D=(N+1)/2, no edge": (12, "(N+1)/2", False), "alpha 12, D=(N-1)/2, no edge": (12, "(N-1)/2", False)}.items():
        h = window(N, alpha, Dk, edge)
        if np.any(h <= 0): res[name] = "has zero weights"; continue
        out = []
        for o in (0, 1, 2, 5, 10, 40, N - K - 5, N - K - 1, N - K):
            # x1: edge probe pre-divided by the hypothesised weights -> windowed probe = `probe` if h is right
            x1 = np.zeros(n); x1[first + o:first + o + K] = probe / h[o:o + K]
            x2 = np.zeros(n); x2[first + j0:first + j0 + K] = probe / h[j0:j0 + K]
            d = fmt_frame(x1, sr, ts, wl, i)[1] - fmt_frame(x2, sr, ts, wl, i)[1]
            out.append(f"{o}:{float(np.nanmax(np.abs(d))):.1e}")
        res[name] = " ".join(out)
    print(f"sr {sr} wl {wl} N {N} c {c:.3f}")
    for k_, v in res.items(): print(f"    {k_}: {v}")
