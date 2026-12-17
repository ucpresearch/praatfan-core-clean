"""s85: s83/s84 were invalid within `order` samples of the window ends: a textbook Burg recursion sums its
forward/backward errors over the frame, so a probe closer than the LPC order (10) to an end is not
shift-equivalent. Here: own textbook Burg (reflection k = 2 sum(f b)/sum(f^2+b^2)) + polynomial roots, compared
with Praat (a) on full-frame noise, (b) on a probe at the window ends pre-divided by the hypothesized weights.
Pre-emphasis from 1e6 Hz (none). Residual = max |dHz| over the formant frequencies both sides report."""
import numpy as np
from common import *
from s82_formant_window import window
def burg(x, m):
    f = x.copy(); b = x.copy(); a = np.array([1.0])
    for i in range(m):
        ff = f[i + 1:]; bb = b[i:-1]
        k = -2 * np.dot(ff, bb) / (np.dot(ff, ff) + np.dot(bb, bb))
        fn = ff + k * bb; bn = bb + k * ff
        f = np.concatenate([f[:i + 1], fn]); b = np.concatenate([b[:i], bn, [0]])[:len(x)]
        b = np.concatenate([np.zeros(i + 1), bn]); f = np.concatenate([np.zeros(i + 1), fn])
        a = np.concatenate([a, [0]]) + k * np.concatenate([[0], a[::-1]])
    return a
def burg2(x, m):
    n = len(x); f = x.astype(float).copy(); b = x.astype(float).copy(); a = np.array([1.0])
    for i in range(1, m + 1):
        ff = f[i:n]; bb = b[i - 1:n - 1]
        k = -2 * np.dot(ff, bb) / (np.dot(ff, ff) + np.dot(bb, bb))
        nf = ff + k * bb; nb = bb + k * ff
        f[i:n] = nf; b[i:n] = nb
        a = np.concatenate([a, [0]]) + k * np.concatenate([[0], a[::-1]])
    return a
def formants(xw, sr, m=10):
    r = np.roots(burg2(xw, m)); r = r[r.imag > 0]
    fr = np.angle(r) * sr / (2 * np.pi); return np.sort(fr[(fr > 50) & (fr < sr / 2 - 50)])
def praat(x, sr, ts, wl, i):
    f = call(mk(x, sr), "To Formant (burg)", ts, 5, sr / 2, wl, 1e6)
    t = call(f, "Get time from frame number", i + 1)
    v = np.array([call(f, "Get value at time", j, t, "Hertz", "Linear") for j in range(1, 6)])
    return t, v[~np.isnan(v)]
def cmp(a, b):
    return float(np.max(np.abs(a - b))) if len(a) == len(b) and len(a) else np.inf
if __name__ == "__main__":
    rng = np.random.default_rng(5); K = 24
    hyp = {"edge-subtracted, D=(N+1)/2": (12, "(N+1)/2", True), "edge-subtracted, D=N/2": (12, "N/2", True),
           "edge-subtracted, D=(N-1)/2": (12, "(N-1)/2", True), "plain gauss, D=(N+1)/2": (12, "(N+1)/2", False), "plain gauss, D=(N-1)/2": (12, "(N-1)/2", False)}
    for sr, wl, ts in ((11000, 0.025, 0.0101), (11000, 0.0251, 0.00737), (10000, 0.02013, 0.0101), (8000, 0.0133, 0.00737)):
        W = wl * sr; N = 2 * int(np.floor(W)); n = int(sr * (2 * wl + 0.05)); i = 2
        x = rng.standard_normal(n); t, pv = praat(x, sr, ts, wl, i); c = t * sr - 0.5; first = int(np.ceil(c)) - int(np.floor(W))
        print(f"sr {sr} wl {wl} W {W:.2f} N {N} c {c:.3f} first {first}")
        h0 = window(N, 12, "(N+1)/2", True); probe = rng.standard_normal(K)
        for name, (al, Dk, ed) in hyp.items():
            h = window(N, al, Dk, ed)
            line = f"    {name}: full-frame noise {cmp(formants(x[first:first + N] * h, sr), pv):.1e}"
            if np.all(h > 0):
                for o in (0, 1, 2, 4, N - K - 2, N - K - 1, N - K):
                    y = np.zeros(n); y[first + o:first + o + K] = probe / h0[o:o + K]     # same Praat input for every hypothesis
                    _, pe = praat(y, sr, ts, wl, i)
                    line += f" | o={o}: {cmp(formants(y[first:first + N] * h, sr), pe):.1e}"
            else: line += " | (zero weights at the ends: probe test not applicable)"
            print(line)
