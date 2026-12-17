"""s28: very_accurate off. For each candidate: does depth min(70, M-nl) fit, or does min(700, M-nl) fit?
Tabulate by candidate position in the list, strength rank, and floor(lag)."""
import numpy as np, collections
from common import *
from model import *
from s12_model_raw import lp_noise
sr = 16000; n = 5000; F = 75.0
P = sr / F; M = 2 * int(P // 2) - 2
for name, x in (("white", lp_noise(n, sr, 9000, 5)), ("lp4000", lp_noise(n, sr, 4000, 4)), ("lp1500", lp_noise(n, sr, 1500, 3))):
    for ceiling in (7900.0, 3000.0, 600.0):
        tab = collections.Counter(); ex = []
        for t, inten, cands in frames(pitch_cc(x, sr, F, ceiling, time_step=0.0101, maxc=80))[2:-2]:
            r = raw_r(x, sr, F, t, Lmax=M)
            voiced = [(i, f, s) for i, (f, s) in enumerate(cands) if f > 0]
            order = sorted(voiced, key=lambda q: -q[2])
            for i, f, s in voiced:
                tau = sr / f; nl = int(tau)
                if nl >= M - 2: continue
                e70 = abs(s - interp_fast(r, tau, min(70, M - nl))); e700 = abs(s - interp_fast(r, tau, min(700, M - nl)))
                kind = "d70" if e70 < 1e-12 else ("d700" if e700 < 1e-12 else "neither")
                if M - nl <= 70: kind = "same" if e70 < 1e-12 else "neither"
                tab[kind] += 1
                if kind in ("d700", "neither"): ex.append((nl, round(f, 1), f > ceiling, kind))
        c = collections.Counter(ex)
        print(name, "ceiling", ceiling, dict(tab), "| non-d70 cases (floor lag, f>ceiling, kind):", sorted(set((a, d_, k) for a, b, d_, k in ex))[:12])
