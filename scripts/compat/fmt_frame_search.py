"""Formant frames, Praat's own resampled sound as input, conventions varied;
F1-F3 against Praat's formants at Praat's frame times."""
import os, glob, itertools
import numpy as np
import parselmouth
from parselmouth.praat import call
import praatfan.formant as F

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
CE, WL = 5500.0, 0.025


def frame(y, sr, x1, t, o, pre_whole):
    n = int(round(2 * WL * sr))
    if o["odd"] and n % 2 == 0:
        n += 1
    pos = (t - x1) * sr
    c = int(np.floor(pos + 0.5)) if o["c"] == "round" else int(np.floor(pos))
    a = c - n // 2 + o["sh"]
    if a < 1 or a + n > len(y):
        return None
    if o["pre"] == "whole":
        seg = pre_whole[a:a + n]
    else:
        alpha = np.exp(-2 * np.pi * 50.0 / sr)
        seg = y[a:a + n] - alpha * y[a - 1:a + n - 1]
        if o["pre"] == "frame0":
            seg = seg.copy(); seg[0] = y[a]
    w = F._gaussian_window(n) if o["win"] == "g12" else np.exp(-12 * ((np.arange(n) - (n - 1) / 2) / ((n - 1) / 2 + o["win"])) ** 2)
    if o["win"] != "g12":
        e = np.exp(-12 * ((n - 1) / 2 / ((n - 1) / 2 + o["win"])) ** 2); w = (w - e) / (1 - e)
    coeffs = F._burg_lpc(seg * w, 10)
    pts = F._roots_to_formants(F._lpc_roots(coeffs), sr, 50.0, CE - 50.0)
    return [p.frequency for p in pts[:5]]


probes = []
for f in sorted(glob.glob(ROOT + "/dev/timit_*.wav"))[:int(os.environ.get("NF", "6"))]:
    s = parselmouth.Sound(f)
    r = call(s, "Resample", 2 * CE, 50)
    y = r.values[0]; sr = r.sampling_frequency; x1 = r.x1
    alpha = np.exp(-2 * np.pi * 50.0 / sr)
    pw = np.r_[y[0], y[1:] - alpha * y[:-1]]
    fo = call(s, "To Formant (burg)", 0, 5, CE, WL, 50)
    for i in range(1, fo.nx + 1, 2):
        t = fo.xs()[i - 1]
        nf = call(fo, "Get number of formants", i)
        if nf >= 3:
            ref = [call(fo, "Get value at time", k, t, "Hertz", "Linear") for k in (1, 2, 3)]
            probes.append((y, sr, x1, t, pw, ref))
print("probes", len(probes))
res = []
for odd, c, sh, pre, win in itertools.product([True, False], ["round", "floor"], [0, 1], ["whole", "frame", "frame0"], ["g12", 0.5, 1.0]):
    o = dict(odd=odd, c=c, sh=sh, pre=pre, win=win)
    d = []
    for y, sr, x1, t, pw, ref in probes:
        q = frame(y, sr, x1, t, o, pw)
        if q is None or len(q) < 3:
            continue
        d.append([q[k] - ref[k] for k in range(3)])
    d = np.abs(np.array(d))
    res.append((np.median(d[:, 0]), np.percentile(d[:, 0], 90), np.median(d[:, 1]), np.median(d[:, 2]), str(o)))
for r in sorted(res)[:10]:
    print("F1 med %.2e p90 %.2e | F2 med %.2e | F3 med %.2e | %s" % r)
