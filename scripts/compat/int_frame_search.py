"""Intensity, one frame at a time, many conventions, against Praat's values
(cached by devset.py). Which convention reproduces Praat?"""
import os, glob, itertools
import numpy as np
import soundfile as sf
from scipy.special import i0

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
MINP = 100.0


def kaiser_at(x, beta=20.0):
    """x in [-1, 1]."""
    return i0(beta * np.sqrt(np.clip(1 - x * x, 0, None))) / i0(beta)


def value(x, sr, t, o):
    T = o.get("dur", 6.4) / MINP           # physical window duration
    beta = o.get("beta", 20.0); pw = o.get("pow", 1)
    if o["grid"] == "exact":               # window evaluated at sample times
        k0 = int(np.ceil((t - T / 2) * sr - 0.5)); k1 = int(np.floor((t + T / 2) * sr - 0.5))
        k = np.arange(k0, k1 + 1)
        tk = (k + 0.5) / sr if o["toff"] == "half" else k / sr
        w = kaiser_at((tk - t) / (T / 2), beta) ** pw
    else:
        n = int(round(T * sr))
        if o["grid"] == "odd" and n % 2 == 0:
            n += 1
        c = int(np.floor(t * sr - (0.5 if o["toff"] == "half" else 0.0) + 0.5))
        k = np.arange(c - n // 2, c - n // 2 + n)
        mid = (n - 1) / 2.0
        den = mid + o.get("dd", 0.0)
        w = kaiser_at((np.arange(n) - mid) / den, beta) ** pw
    if k[0] < 0 or k[-1] >= len(x):
        return None
    seg = x[k]
    if o["mean"] == "plain":
        seg = seg - seg.mean()
    elif o["mean"] == "weighted":
        seg = seg - np.sum(seg * w) / np.sum(w)
    ms = np.sum(seg * seg * w) / np.sum(w)
    return 10 * np.log10(ms / 4e-10) if ms > 0 else -np.inf


files = sorted(glob.glob(ROOT + "/dev/timit_*.wav"))[:12]
probes = []
for f in files:
    x, sr = sf.read(f)
    import parselmouth
    from parselmouth.praat import call
    it = call(parselmouth.Sound(f), "To Intensity", 100, 0, "yes" if os.environ.get("SM", "yes") == "yes" else "no")
    for t, v in list(zip(it.xs(), it.values[0]))[5:-5:3]:
        probes.append((x, sr, t, v))
print("probes", len(probes))
res = []
for grid, dd, n_adj in itertools.product(["odd", "even"], [0.0, 0.5, 1.0, 1.5, 2.0], [0]):
    o = dict(grid=grid, toff="half", mean="none", dd=dd)
    d = [value(x, sr, t, o) - v for x, sr, t, v in probes]
    d = np.array([q for q in d if q is not None and np.isfinite(q)])
    res.append((np.median(np.abs(d)), np.percentile(np.abs(d), 99), np.max(np.abs(d)), o))
for r in sorted(res, key=lambda z: z[0])[:6]:
    print(f"med {r[0]:.2e} p99 {r[1]:.2e} max {r[2]:.2e} {r[3]}")
