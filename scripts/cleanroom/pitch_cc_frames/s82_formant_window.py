"""s82: Formant (burg) window weights, without implementing LPC. Pre-emphasis from 1e6 Hz (alpha = 0, s80).
The sound is zero except a K-sample random probe. If the window weights are h[i] (i = 0..N-1 inside the
window of s81), then Praat's result for the probe at window offset o must equal Praat's result for the
re-weighted probe  probe[m]*h[o+m]/h[j0+m]  placed at the window center offset j0 (LPC roots are scale-free).
Residual = max |difference| in Hz over F1..F3, B1..B3 of that frame, for a family of window hypotheses.
Also: frame grid rule for Formant (burg)."""
import numpy as np, itertools
from common import *

def fmt_frame(x, sr, ts, wl, i, pre=1e6):
    f = call(mk(x, sr), "To Formant (burg)", ts, 5, sr / 2, wl, pre)
    t = call(f, "Get time from frame number", i + 1)
    v = [call(f, "Get value at time", j, t, "Hertz", "Linear") for j in (1, 2, 3)] + [call(f, "Get bandwidth at time", j, t, "Hertz", "Linear") for j in (1, 2, 3)]
    return t, np.array(v)

def window(N, alpha, Dkind, edge, kind="gauss"):
    i = np.arange(N); mid = (N - 1) / 2
    D = {"N/2": N / 2, "(N+1)/2": (N + 1) / 2, "(N-1)/2": (N - 1) / 2}[Dkind]
    ph = (i - mid) / D
    if kind == "hann": return 0.5 + 0.5 * np.cos(np.pi * ph)
    g = np.exp(-alpha * ph * ph)
    if edge: g = (g - np.exp(-alpha)) / (1 - np.exp(-alpha))
    return g

if __name__ == "__main__":
    # frame grid
    ok = tot = 0
    for sr, n, ts, wl in itertools.product((11000, 10000, 8000), (4000, 5517, 3001), (0.01, 0.0037, 0.0101), (0.025, 0.0251, 0.0133, 0.03017)):
        f = call(mk(np.random.default_rng(0).standard_normal(n) * 0.1, sr), "To Formant (burg)", ts, 5, sr / 2, wl, 50)
        dur = n / sr; nf = int(np.floor((dur - 2 * wl) / ts)) + 1; t1 = 0.5 * dur - 0.5 * (nf - 1) * ts
        ok += call(f, "Get number of frames") == nf and abs(call(f, "Get time from frame number", 1) - t1) < 1e-12; tot += 1
    print(f"frame grid nf = floor((dur - 2*wl)/ts)+1, centered: fits {ok} of {tot}")
    K = 24; rng = np.random.default_rng(4)
    hyps = []
    for alpha in (8, 10, 11, 11.5, 12, 12.5, 13, 14, 16):
        for Dk in ("N/2", "(N+1)/2", "(N-1)/2"):
            for edge in (True, False): hyps.append((f"gauss alpha={alpha} D={Dk} edge_subtracted={edge}", alpha, Dk, edge, "gauss"))
    hyps += [(f"hann D={Dk}", 0, Dk, False, "hann") for Dk in ("N/2", "(N+1)/2")]
    tab = {h[0]: [] for h in hyps}
    for sr, wl, ts in ((11000, 0.025, 0.0101), (11000, 0.0251, 0.00737), (10000, 0.02013, 0.0101)):
        W = wl * sr; N = 2 * int(np.floor(W)); n = int(sr * (2 * wl + 0.05)); i = 2
        t, _ = fmt_frame(rng.standard_normal(n), sr, ts, wl, i)
        c = t * sr - 0.5; first = int(np.ceil(c)) - int(np.floor(W))
        probe = rng.standard_normal(K); j0 = N // 2 - K // 2
        for o in (0, 1, 3, 10, 40, 120, N - K - 5, N - K):
            x1 = np.zeros(n); x1[first + o:first + o + K] = probe
            v1 = fmt_frame(x1, sr, ts, wl, i)[1]
            for name, alpha, Dk, edge, kind in hyps:
                h = window(N, alpha, Dk, edge, kind)
                x2 = np.zeros(n); x2[first + j0:first + j0 + K] = probe * h[o:o + K] / h[j0:j0 + K]
                v2 = fmt_frame(x2, sr, ts, wl, i)[1]
                tab[name].append((o, float(np.nanmax(np.abs(v1 - v2))) if not np.all(np.isnan(v1 - v2)) else np.nan))
    rank = sorted(tab.items(), key=lambda q: np.nanmax([e for _, e in q[1]]))
    print("hypothesis: max residual (Hz) over 3 settings x 8 offsets; residual at offset 0 (outermost samples) per setting")
    for name, lst in rank[:8]:
        print(f"   {name}: max {np.nanmax([e for _, e in lst]):.2e} | offset-0 residuals {[f'{e:.1e}' for o, e in lst if o == 0]} | interior max {np.nanmax([e for o, e in lst if 10 <= o <= 120]):.1e}")
