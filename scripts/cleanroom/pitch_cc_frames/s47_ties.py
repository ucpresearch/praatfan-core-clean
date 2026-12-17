"""s47: ties. Frames where c = t*sr-0.5 and/or c-P are integers in exact arithmetic. For each such frame find
which (start, k) reproduces Praat (start = segment-1 start, k = 'floor(c)' used by the mean window
[k-floor(P)+1, k+floor(P)]), among start in {rc-P-1, rc-P}, k in {rc-1, rc} (rc = round(c)).
Then test floating-point expressions for start and k computed from Praat's own t."""
import numpy as np, itertools, collections
from common import *
from s12_model_raw import lp_noise
from model import interp_rule

def raw_sk(x, sr, F, start, k):
    P = sr / F; M = 2 * int(P // 2) - 2; hp = int(np.floor(P))
    m = x[k - hp + 1:k + hp + 1].mean()
    w = x[start:start + 2 * M + 1] - m
    u = w[:M]; r = np.zeros(M + 1)
    for L in range(M + 1):
        v = w[L:L + M]; r[L] = np.dot(u, v) / np.sqrt(np.dot(u, u) * np.dot(v, v))
    return r, M

exprs = {
 "floor(t*sr - 0.5 - sr/F)": lambda t, sr, F: np.floor(t * sr - 0.5 - sr / F),
 "floor((t - 1/F)*sr - 0.5)": lambda t, sr, F: np.floor((t - 1 / F) * sr - 0.5),
 "floor((t - 1/F - 0.5/sr)*sr)": lambda t, sr, F: np.floor((t - 1 / F - 0.5 / sr) * sr),
 "floor((t - 1/F - 0.5/sr)/(1/sr))": lambda t, sr, F: np.floor((t - 1 / F - 0.5 / sr) / (1 / sr)),
 "floor((t - 0.5/sr)/(1/sr) - (1/F)/(1/sr))": lambda t, sr, F: np.floor((t - 0.5 / sr) / (1 / sr) - (1 / F) / (1 / sr)),
 "ceil(t*sr - 0.5 - sr/F) - 1": lambda t, sr, F: np.ceil(t * sr - 0.5 - sr / F) - 1,
 "ceil((t - 1/F - 0.5/sr)/(1/sr)) - 1": lambda t, sr, F: np.ceil((t - 1 / F - 0.5 / sr) / (1 / sr)) - 1,
 "round((t - 1/F)*sr) - 1": lambda t, sr, F: np.floor((t - 1 / F) * sr + 0.5) - 1,
 "round((t - 1/F)/(1/sr)) - 1": lambda t, sr, F: np.floor((t - 1 / F) / (1 / sr) + 0.5) - 1,
}
kexprs = {
 "floor(t*sr - 0.5)": lambda t, sr: np.floor(t * sr - 0.5),
 "floor((t - 0.5/sr)*sr)": lambda t, sr: np.floor((t - 0.5 / sr) * sr),
 "floor((t - 0.5/sr)/(1/sr))": lambda t, sr: np.floor((t - 0.5 / sr) / (1 / sr)),
 "round(t*sr) - 1": lambda t, sr: np.floor(t * sr + 0.5) - 1,
 "ceil(t*sr - 0.5) - 1 ... +1 if int": lambda t, sr: np.ceil(t * sr - 0.5),
}
obs = []
for sr, F in ((16000, 125.0), (16000, 80.0), (16000, 100.0), (8000, 80.0), (8000, 100.0), (22050, 75.0), (44100, 75.0), (16000, 75.0), (11025, 75.0), (16000, 64.0)):
    for step_samples in (160, 137, 101, 80):
        ts = step_samples / sr
        for n in range(int(0.1 * sr), int(0.1 * sr) + 8):
            x = lp_noise(n, sr, sr / 3, 11) + 0.2
            fr = frames(pitch_cc(x, sr, F, sr * 0.49, time_step=ts, maxc=400))
            for t, inten, cands in fr[1:-1]:
                c = t * sr - 0.5; P = sr / F
                tie_c = abs(c - round(c)) < 1e-6; tie_s = abs(c - P - round(c - P)) < 1e-6
                if not (tie_c or tie_s): continue
                rc = int(round(c)); best = None
                starts = (int(round(c - P)) - 1, int(round(c - P))) if tie_s else (int(np.floor(c - P)),)
                ks = (rc - 1, rc) if tie_c else (int(np.floor(c)),)
                for start, k in itertools.product(starts, ks):
                    r, M = raw_sk(x, sr, F, start, k)
                    e = max(abs(s - interp_rule(r, sr / f, M, 70)) for f, s in cands if f > 0 and 4 <= sr / f < M - 1)
                    if best is None or e < best[0]: best = (e, start, k)
                obs.append((sr, F, t, tie_c, tie_s, best))
                break   # one tie frame per sound is enough
print("tie frames:", len(obs), " worst fit of the best (start,k):", max(o[5][0] for o in obs))
c1 = collections.Counter(); c2 = collections.Counter()
for sr, F, t, tie_c, tie_s, (e, start, k) in obs:
    c = t * sr - 0.5; P = sr / F
    if tie_s: c1["start = c-P-1" if start == int(round(c - P)) - 1 else "start = c-P"] += 1
    if tie_c: c2["k = c-1" if k == int(round(c)) - 1 else "k = c"] += 1
print("start at exact ties:", dict(c1)); print("k at exact ties:", dict(c2))
for nm, fn in exprs.items():
    sub = [o for o in obs if o[4]]
    print(f"   start expr {nm}: fits {sum(fn(t, sr, F) == b[1] for sr, F, t, tc, tsx, b in sub)} of {len(sub)}")
for nm, fn in kexprs.items():
    sub = [o for o in obs if o[3]]
    print(f"   k expr {nm}: fits {sum(fn(t, sr) == b[2] for sr, F, t, tc, tsx, b in sub)} of {len(sub)}")
