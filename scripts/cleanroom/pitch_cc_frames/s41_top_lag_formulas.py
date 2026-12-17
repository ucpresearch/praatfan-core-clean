"""s41: floor(lag) == M-2 candidates: try alternative formulas at Praat's lag: linear, Lagrange cubic through
r[M-3..M], Catmull-Rom, parabola through (M-3,M-2,M-1) and (M-2,M-1,M), sinc depth 2 with plain/other windows,
sinc with raw extent M-1 / M+1. Report max error of each over all such candidates."""
import numpy as np
from common import *
from model import *
from s12_model_raw import lp_noise
sr, F, ts = 16000, 77.0, 0.0101
n = 12000; P = sr / F; M = 2 * int(P // 2) - 2
x = lp_noise(n, sr, sr, 5)
errs = {}
def add(k, v): errs.setdefault(k, []).append(abs(v))
cnt = 0
for t, inten, cands in frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400))[1:-1]:
    r = raw_r(x, sr, F, t, Lmax=M + 3)
    for f, s in cands:
        if f <= 0: continue
        tau = sr / f
        if int(tau) != M - 2 or tau - int(tau) > 0.9999: continue
        cnt += 1
        nl = M - 2; p = tau - nl
        y = r[nl - 1:nl + 3]   # M-3..M
        add("linear", s - (y[1] * (1 - p) + y[2] * p))
        xs = np.array([-1, 0, 1, 2.0]); lag = sum(y[i] * np.prod([(p - xs[j]) / (xs[i] - xs[j]) for j in range(4) if j != i]) for i in range(4))
        add("lagrange4", s - lag)
        cr = 0.5 * ((2 * y[1]) + (-y[0] + y[2]) * p + (2 * y[0] - 5 * y[1] + 4 * y[2] - y[3]) * p * p + (-y[0] + 3 * y[1] - 3 * y[2] + y[3]) * p ** 3)
        add("catmull-rom", s - cr)
        for nm, (a, b, c_), x0 in (("parab(M-3..M-1)", (y[0], y[1], y[2]), p), ("parab(M-2..M)", (y[1], y[2], y[3]), p - 1)):
            add(nm, s - (b + 0.5 * (c_ - a) * x0 + 0.5 * (a - 2 * b + c_) * x0 * x0))
        for ext in (M - 1, M, M + 1, M + 2):
            for d in (1, 2, 3):
                add(f"sinc d{d} ext{ext-M:+}", s - interp_fast(r[:ext + 1], tau, d))
        for d in (2,):
            n_ = np.arange(1, d + 1); al = p + n_ - 1; ar = 1 - p + n_ - 1
            add("sinc d2 nowindow", s - (np.dot(r[nl - n_ + 1], np.sinc(al)) + np.dot(r[nl + n_], np.sinc(ar))))
print("candidates", cnt)
for k, v in sorted(errs.items(), key=lambda q: max(q[1])): print(f"   {k}: max|err| {max(v):.2e} median {np.median(v):.2e}")
