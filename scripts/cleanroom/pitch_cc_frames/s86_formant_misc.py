"""s86: (a) the s81 misfits and the non-contiguous s80 settings, frame by frame;
(b) pre-emphasis: own Burg on y[i] = x[i] - a*x[i-1], a = exp(-2 pi F_pre / sr), applied before windowing."""
import numpy as np, json
from common import *
from s82_formant_window import window
from s85_formant_burg_edge import formants, cmp
recs = json.load(open("s80_out.json"))
print("(a) frames not matching first = ceil(c) - floor(W) [-1 with pre-emphasis], last = ceil(c) + floor(W) - 1:")
for r in recs:
    c = np.array(r["times"]) * r["sr"] - 0.5; W = r["wl"] * r["sr"]; pe = 1 if r["pre"] < 1e5 else 0
    for j, (ci, lo, hi) in enumerate(zip(c, r["lo"], r["hi"])):
        plo = int(np.ceil(ci)) - int(np.floor(W)) - pe; phi = int(np.ceil(ci)) + int(np.floor(W)) - 1
        if (lo, hi) != (plo, phi):
            print(f"   sr {r['sr']} wl {r['wl']} ts {r['ts']} frame {j}/{len(c)} c {ci:.4f} W {W:.3f}: measured [{lo},{hi}] predicted [{plo},{phi}] contiguous {r['contiguous']} n {r['n']}")
print("(b) pre-emphasis")
rng = np.random.default_rng(6)
for sr, wl, ts, pre in ((11000, 0.025, 0.0101, 50.0), (10000, 0.02013, 0.00737, 50.0), (8000, 0.0133, 0.0101, 300.0), (11000, 0.0251, 0.0101, 1.0)):
    W = wl * sr; N = 2 * int(np.floor(W)); n = int(sr * (2 * wl + 0.05)); x = rng.standard_normal(n); h = window(N, 12, "(N+1)/2", True)
    f = call(mk(x, sr), "To Formant (burg)", ts, 5, sr / 2, wl, pre); worst = 0; nfr = call(f, "Get number of frames")
    a = np.exp(-2 * np.pi * pre / sr); y = x.copy(); y[1:] -= a * x[:-1]
    for i in range(nfr):
        t = call(f, "Get time from frame number", i + 1); c = t * sr - 0.5; first = int(np.ceil(c)) - int(np.floor(W))
        pv = np.array([call(f, "Get value at time", j, t, "Hertz", "Linear") for j in range(1, 6)]); pv = pv[~np.isnan(pv)]
        worst = max(worst, cmp(formants(y[first:first + N] * h, sr), pv))
    print(f"   sr {sr} wl {wl} pre {pre}: {nfr} frames, max |dHz| own Burg vs Praat {worst:.1e}")
