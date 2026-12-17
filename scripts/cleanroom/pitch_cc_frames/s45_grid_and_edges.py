"""s45: (1) Pitch (cc) frame grid rule: nf = floor((dur - 2/F)/dt)+1, t1 = (dur-(nf-1)dt)/2, dt = time_step or
0.25/F when time_step = 0. (2) first frame when floor(c-P) = -1: zero-padding vs clipping vs Praat.
(3) last frame check (model as is)."""
import numpy as np, itertools
from common import *
from model import *
from s12_model_raw import lp_noise
ok = tot = 0; bad = []
for sr, n, ts, F in itertools.product((16000, 22050, 8000, 44100, 11025), (2000, 3517, 5001, 4096), (0.0, 0.01, 0.0037, 0.0101), (75.0, 93.0, 110.5, 61.0, 80.0, 125.0)):
    if n / sr < 3 / F: continue
    p = pitch_cc(np.zeros(n) + 0.01, sr, F, 600, time_step=ts)
    dur = n / sr; dt = ts if ts > 0 else 0.25 / F
    nf = int(np.floor((dur - 2 / F) / dt)) + 1; t1 = 0.5 * dur - 0.5 * (nf - 1) * dt   # (v1 had +1e-12 inside floor: 473/476, the 3 misfits were exact ties); t1 = 0.5 * dur - 0.5 * (nf - 1) * dt
    good = p.get_number_of_frames() == nf and abs(p.get_time_from_frame_number(1) - t1) < 1e-12 and abs(p.get_time_step() - dt) < 1e-15
    ok += good; tot += 1
    if not good: bad.append((sr, n, ts, F, p.get_number_of_frames(), nf, p.get_time_from_frame_number(1), t1))
print(f"(1) grid rule fits {ok} of {tot}", bad[:5])
# (2)/(3)
def raw_pad(x, sr, F, t, pad):
    P = sr / F; M = 2 * int(P // 2) - 2
    xx = np.concatenate([np.zeros(4) if pad == "zero" else np.full(4, x[0]), x])
    return raw_r(xx, sr, F, t + 4 / sr, Lmax=M), M
cnt = 0
for sr, F, n in ((16000, 100.0, 967), (16000, 75.0, 2001), (8000, 93.0, 1203), (22050, 110.5, 3001), (16000, 80.0, 1500), (11025, 75.0, 1700)):
    for ts in (0.0101, 0.00737, 0.0113, 0.009):
        x = lp_noise(n, sr, sr / 3, 11) + 0.2
        fr = frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400))
        t = fr[0][0]; c = t * sr - 0.5; P = sr / F
        if np.floor(c - P) >= 0: continue
        cnt += 1
        line = f"(2) sr {sr} F {F} ts {ts}: first frame c-P = {c-P:.4f}:"
        for pad in ("zero", "repeat"):
            r, M = raw_pad(x, sr, F, t, pad)
            e = [abs(s - interp_rule(r, sr / f, M, 70)) for f, s in fr[0][2] if f > 0 and 4 <= sr / f < M - 1]
            line += f" pad={pad}: n={len(e)} max|err| {max(e):.1e};"
        # last frame
        tl = fr[-1][0]; r = raw_r(x, sr, F, tl, Lmax=2 * int(P // 2) - 2); M = len(r) - 1
        e = [abs(s - interp_rule(r, sr / f, M, 70)) for f, s in fr[-1][2] if f > 0 and 4 <= sr / f < M - 1]
        print(line, f"| last frame hi={frame_bounds(sr, F, tl)[1]} n-1={n-1} max|err| {max(e):.1e}")
print("first frames starting before the sound:", cnt)
