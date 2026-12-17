"""Exploration script for the eq. 22 taper and depth (docs/compat-findings.md,
"S: sinc refinement"). Kept as run on 2026-12-08: the option grid near the end
was edited between runs (depths 3..300, tapers d / d+0.5 / d+1 / eq22, window
variants); restore those lists to repeat a sweep."""
import os, sys, glob, itertools
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.optimize import minimize_scalar

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
FL, CE = 75.0, 600.0


TAPER = "d+0.5"
def sinc_at(r, x, depth):
    i0 = int(np.floor(x))
    i = np.arange(i0 - depth + 1, i0 + depth + 1)
    v = r[np.minimum(np.abs(i), len(r) - 1)]
    phi = x - i
    if TAPER == "eq22":
        fraction_left = x - i0
        den = np.where(i <= i0, fraction_left + depth, (1 - fraction_left) + depth)
        a = np.abs(phi)
    else:
        den = {"d": depth, "d+0.5": depth + 0.5, "d+1": depth + 1.0}[TAPER]; a = phi
    return float(np.sum(v * np.sinc(phi) * (0.5 + 0.5 * np.cos(np.pi * a / den))))


def frame_ac(x, sr, t, opt):
    nwin_exact = 3.0 / FL * sr
    n = {"round": int(round(nwin_exact)), "floor": int(nwin_exact), "ceil": int(np.ceil(nwin_exact)),
         "round+1": int(round(nwin_exact)) + 1}[opt["n"]]
    c = t * sr
    if opt["c"] == "round":
        start = int(np.floor(c + 0.5)) - n // 2
    elif opt["c"] == "floor":
        start = int(np.floor(c)) - n // 2
    else:   # first sample at or after t - n/2/sr
        start = int(np.ceil(c - n / 2.0))
    if opt.get("w") == "exact":
        T = 3.0 / FL
        k0 = int(np.ceil((t - T / 2) * sr)); k1 = int(np.floor((t + T / 2) * sr))
        seg = x[max(0, k0): k1 + 1]
        if k0 < 0 or len(seg) < k1 - k0 + 1:
            return None
        tk = np.arange(k0, k1 + 1) / sr
        seg = seg - seg.mean()
        w = 0.5 - 0.5 * np.cos(2 * np.pi * (tk - (t - T / 2)) / T)
        n = len(seg)
    else:
        seg = x[max(0, start): start + n]
        if len(seg) < n:
            return None
        seg = seg - seg.mean()
        d = {"n-1": n - 1, "n": n, "n+1": n + 1}[opt["h"]]
        k = np.arange(n) + (1 if opt["h"] == "n+1" else 0)
        w = 0.5 - 0.5 * np.cos(2 * np.pi * k / d)
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    def ac(v):
        X = np.fft.rfft(v, nfft); return np.fft.irfft(X.real ** 2 + X.imag ** 2, nfft)[:n]
    r = ac(seg * w)
    window_autocorrelation = ac(w)
    normalized_correlation = (r / r[0]) / (window_autocorrelation / window_autocorrelation[0])
    lo, hi = int(sr / CE), int(sr / FL)
    best = None
    for m in range(max(2, lo), min(hi, n - 2)):
        if normalized_correlation[m] > normalized_correlation[m - 1] and normalized_correlation[m] > normalized_correlation[m + 1]:
            res = minimize_scalar(lambda q: -sinc_at(normalized_correlation, q, opt["d"]), bounds=(m - 1, m + 1),
                                  method="bounded", options={"xatol": 1e-10})
            val = -res.fun
            sc = val + 0.01 * np.log2(sr / res.x / FL)
            if best is None or sc > best[2]:
                best = (sr / res.x, val, sc)
    return best


if __name__ == "__main__":
    files = sorted(glob.glob(ROOT + "/dev/timit_*.wav"))[:20]
    probes = []
    for f in files:
        s = parselmouth.Sound(f)
        pp = call(s, "To Pitch (ac)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
        x = s.values[0]; sr = s.sampling_frequency
        for i in range(pp.n_frames):
            cs = [(c.frequency, c.strength) for c in pp.get_frame(i + 1).candidates if 0 < c.frequency <= CE]
            if cs:
                F, S = max(cs, key=lambda c: c[1] + 0.01 * np.log2(c[0] / FL))
                if 0.45 < S < 0.9:
                    probes.append((x, sr, pp.xs()[i], F, S))
    rng = np.random.default_rng(0)
    probes = [probes[i] for i in rng.choice(len(probes), size=min(150, len(probes)), replace=False)]
    print("probes", len(probes))
    grid = [dict(n=n, c=c, h=h, d=d) for n, c, h, d in itertools.product(
        ["round"], ["round"], ["n-1"], [10, 30, 50, 70, 100, 200, 300])]
    out = []
    import itertools as _it
    grid = []
    for tp in ("eq22",):
        for d in (70,):
            grid.append(dict(n="round", c="round", h="n-1", d=d, tp=tp))
            grid.append(dict(n="round", c="round", h="n-1", d=d, tp=tp, w="exact"))
    for opt in grid:
        TAPER = opt["tp"]; globals()["TAPER"] = TAPER
        dF, dS = [], []
        for x, sr, t, F, S in probes:
            b = frame_ac(x, sr, t, opt)
            if b is None:
                continue
            dF.append(abs(b[0] - F)); dS.append(abs(b[1] - S))
        out.append((np.median(dS), np.median(dF), np.percentile(dS, 90), opt))
    for o in sorted(out, key=lambda z: z[0])[:2]:
        print(f"dS med {o[0]:.2e} p90 {o[2]:.2e}  dF med {o[1]:.2e}  {o[3]}")

    TAPER = "eq22"; globals()["TAPER"] = "eq22"
    opt = dict(n="round", c="round", h="n-1", d=70)
    rows = []
    for x, sr, t, F, S in probes:
        b = frame_ac(x, sr, t, opt)
        if b: rows.append((S, b[1] - S, F, b[0] - F))
    r = np.array(rows)
    print("signed dS: mean %+.2e med %+.2e; corr with S %.3f, with F %.3f" % (r[:,1].mean(), np.median(r[:,1]), np.corrcoef(r[:,0], r[:,1])[0,1], np.corrcoef(r[:,2], r[:,1])[0,1]))
    print("ours > 1 count", np.sum(r[:,0]+r[:,1] > 1), " Praat > 1 count", np.sum(r[:,0] > 1))
    for row in sorted(rows, key=lambda z: -abs(z[1]))[:12]: print(["%.6f" % v for v in row])
