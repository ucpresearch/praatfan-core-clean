"""s36: detail of s35 mismatches: (1) predicted candidates that Praat lacks: their raw r[L], strength, lag;
(2) Praat candidates without prediction; (3) the constant 3.8e-7 strength error on the 'harmonic' signal."""
import numpy as np, collections
from common import *
from model import *
from s35_full_candidates import signals
sr, F, ts = 16000, 77.0, 0.0101
n = int(0.12 * sr); P = sr / F; M = 2 * int(P // 2) - 2
sg = signals(sr, n)
for name in ("white", "harmonic"):
    x = sg[name]
    extra = []; missing = []; kept = []
    for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400))[1:-1]:
        pred, r = candidates(x, sr, F, t)
        pc = [(sr / f, s) for f, s in cands if f > 0]
        for lag, s, L, v in pred:
            hit = [q for q in pc if abs(q[0] - lag) < 1e-3]
            (kept if hit else extra).append((round(r[L], 5), round(s, 5), round(lag, 3), L))
            if hit and name == "harmonic": print(f"   harmonic: lag praat {hit[0][0]:.9f} model {lag:.9f} s praat {hit[0][1]:.12f} model {s:.12f} raw r[L] {r[L]:.9f}")
        for lag, s in pc:
            if not [q for q in pred if abs(q[0] - lag) < 1e-3]: missing.append((round(lag, 4), round(s, 6), round(r[int(round(lag))], 5)))
    print(name, "kept", len(kept), "extra(pred only)", len(extra), "missing(praat only)", len(missing))
    if extra:
        e = np.array(extra); k = np.array(kept)
        print("   extra: raw r[L] range", e[:, 0].min(), e[:, 0].max(), " strength range", e[:, 1].min(), e[:, 1].max(), "lags", sorted(set(e[:, 3].astype(int)))[:10], "...")
        print("   kept : raw r[L] range", k[:, 0].min(), k[:, 0].max(), " strength range", k[:, 1].min(), k[:, 1].max())
    print("   missing:", missing[:10])
