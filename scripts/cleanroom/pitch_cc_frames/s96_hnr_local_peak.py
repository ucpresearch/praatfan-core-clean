"""s96: which samples count toward the local peak of a Harmonicity (cc) frame.

Harmonicity does not expose the per-frame peak ratio that Pitch does, so the
region is read from the silence decision. The sound is a faint harmonic tone
(amplitude 0.01) with one loud sample (1.0) far from the part analyzed, so
with silence threshold 0.1 every frame is silent (-200 dB), and one probe
sample (0.5): a frame gets a value only if the probe counts toward its
local peak. The time step is one sample, so every offset

    d = (index of the probe) - (frame time * rate - 0.5)

is visited. Prints the lowest and highest offset with a value and the number
of silent frames between them, then scores generated rules on the on/off
pattern of every frame (a rule is exact when it misplaces no frame):

  "k": samples k - a + 1 .. k + a, k = floor((t - x1) / dx)
  "run": N samples starting at round(t * rate - 0.5 - (N - 1) / 2)

with a = g(A / 2) + b and N = 2 g(A / 2) + b; g in floor, ceil, round; A in
P (one period of the floor), w P, (w + 1) P; b in -3..3; each also capped
at M = 2 floor(w P / 2) - 2 samples in total.
"""
import itertools, numpy as np
from common import *

def observe(sr, F, w, seed):
    P = sr / F
    n = int((w + 1) * P * 6) + 400
    tt = np.arange(n) / sr; rng = np.random.default_rng(seed)
    x = 0.01 * sum(np.sin(2 * np.pi * h * 1.7 * F * tt + h) / h for h in range(1, 5)) + 1e-4 * rng.standard_normal(n)
    x[5] = 1.0
    p = n // 2 + 7
    x[p] += 0.5
    h = call(mk(x, sr), "To Harmonicity (cc)", 1.0 / sr, F, 0.1, w)
    v = h.values[0]; t = np.array([call(h, "Get time from frame number", i + 1) for i in range(len(v))])
    d = p - (t * sr - 0.5)
    on = v > -199
    near = np.abs(d) < (w + 1) * P
    return d[near], on[near], t[near], p

G = {"floor": np.floor, "ceil": np.ceil, "round": lambda z: np.floor(z + 0.5)}
rows = []; frames_seen = []
for sr in (16000.0, 22050.0, 11025.0):
    for F in (75.0, 110.0, 150.0):
        for w in (1.0, 1.5, 2.0, 3.0, 4.5):
            d, on, t, p = observe(sr, F, w, 3)
            if not on.any(): print(f"sr {sr} F {F} w {w}: no frame has a value"); continue
            lo, hi = d[on].min(), d[on].max()
            holes = int(np.sum((d > lo) & (d < hi) & ~on))
            print(f"sr {sr:.0f} floor {F:.0f} periods {w}: P {sr/F:.2f}  offsets with a value {lo:.2f} .. {hi:.2f} ({hi - lo + 1:.0f} samples), silent frames inside {holes}")
            frames_seen.append((sr, F, w, t, on, p))
total = sum(len(f[3]) for f in frames_seen)
scores = []
for (gn, g), an, b, cap, kind in itertools.product(G.items(), ("P", "w P", "(w+1) P"), range(-3, 4), (False, True), ("k", "run")):
    wrong = 0
    for sr, F, w, t, on, p in frames_seen:
        P = sr / F; A = {"P": P, "w P": w * P, "(w+1) P": (w + 1) * P}[an]; M = 2 * int(np.floor(w * P / 2)) - 2
        if kind == "k":
            a = int(g(A / 2)) + b
            k = np.floor((t - 0.5 / sr) * sr).astype(int)
            first, last = k - a + 1, k + a
            if cap and 2 * a > M:
                first = np.floor(t * sr - 0.5 - 0.5 * (M - 1) + 0.5).astype(int); last = first + M - 1
        else:
            N = 2 * int(g(A / 2)) + b
            if cap: N = min(N, M)
            first = np.floor(t * sr - 0.5 - 0.5 * (N - 1) + 0.5).astype(int); last = first + N - 1
        wrong += int(np.sum(((first <= p) & (p <= last)) != on))
    name = (f"k - a + 1 .. k + a, a = {gn}({an} / 2){b:+d}" if kind == "k" else f"run of N = 2 {gn}({an} / 2){b:+d}") + (", at most M samples" if cap else "")
    scores.append((wrong, name))
scores.sort()
print(f"{len(scores)} rules scored on {total} frames; frames misplaced:")
for wrong, name in scores[:8]: print(f"   {wrong:5d}  {name}")
