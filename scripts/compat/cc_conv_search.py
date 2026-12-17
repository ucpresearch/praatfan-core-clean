"""Standalone CC frame conventions vs Praat's candidates (best candidate
<= ceiling per voiced frame). Refinement: eq. 22, depth 70 limited
symmetrically by the distance to lag 0."""
import os, glob, itertools
import numpy as np
import parselmouth
from parselmouth.praat import call
import praatfan.pitch as P

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
FL, CE = 75.0, 600.0


def sinc_sym(r, x, depth=70):
    i0 = int(np.floor(x)); d = min(depth, i0, len(r) - 2 - i0); fraction_left = x - i0
    i = np.arange(i0 - d + 1, i0 + d + 1); phi = x - i
    den = np.where(i <= i0, fraction_left + d, (1 - fraction_left) + d)
    return float(np.sum(r[i] * np.sinc(phi) * (0.5 + 0.5 * np.cos(np.pi * np.abs(phi) / den))))


def cc(x, sr, t, o):
    n = int(round(2.0 / FL * sr))                     # CC pitch window: 2 periods
    c = int(np.floor(t * sr + 0.5)) if o["c"] == "t" else int(np.floor(t * sr - 0.5 + 0.5))
    hw = n // 2
    a = c - hw + o["a"]
    L = o["L"](sr)
    maxlag = int(np.floor(sr / FL)) + 72
    if a < 0 or a + L + maxlag > len(x):
        return None
    if o["mean"] == "frame":
        mu = x[c - hw:c - hw + n].mean()
    elif o["mean"] == "span":
        mu = x[a:a + L + maxlag - 72].mean()
    else:
        mu = 0.0
    y = x[a:a + L + maxlag] - mu
    u = y[:L]; fixed_energy = u @ u
    r = np.zeros(maxlag)
    for k in range(maxlag):
        v = y[k:k + L]; shifted_energy = v @ v
        r[k] = (u @ v) / np.sqrt(fixed_energy * shifted_energy) if fixed_energy > 0 and shifted_energy > 0 else 0.0
    return r


def best(r, sr):
    lo, hi = int(np.ceil(sr / CE)) - 1, int(np.floor(sr / FL))
    out = []
    for m in range(max(2, lo), hi + 1):
        if r[m] > r[m - 1] and r[m] > r[m + 1]:
            q, h = P._brent_max(lambda z: sinc_sym(r, z), m - 1.0, m + 1.0)
            out.append((h, sr / q))
    return max(out) if out else None


probes = []
for f in sorted(glob.glob(ROOT + "/dev/timit_*.wav"))[:int(os.environ.get("NF", "6"))]:
    s = parselmouth.Sound(f); x = s.values[0]; sr = s.sampling_frequency
    pp = call(s, "To Pitch (cc)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
    for i in range(1, pp.n_frames + 1, 3):
        fr = pp.get_frame(i)
        cs = [(c.strength, c.frequency) for c in fr.candidates if 75 < c.frequency <= 600]
        if cs and max(cs)[0] > 0.6:
            probes.append((x, sr, pp.get_time_from_frame_number(i), max(cs)))
print("probes", len(probes))
res = []
Ls = {"r(ppw-1)P-3": lambda sr: int(round(sr / FL)) - 3, "r(P)": lambda sr: int(round(sr / FL)),
      "fl(P)": lambda sr: int(np.floor(sr / FL)), "r(P)+1": lambda sr: int(round(sr / FL)) + 1}
for (lk, L), a, mean, cflag in itertools.product(Ls.items(), [-2, -1, 0, 1], ["frame", "span", "none"], ["t", "h"]):
    o = dict(L=L, a=a, mean=mean, c=cflag)
    dF, dS = [], []
    for x, sr, t, (S, F) in probes:
        r = cc(x, sr, t, o)
        if r is None: continue
        b = best(r, sr)
        if b is None: continue
        dS.append(b[0] - S); dF.append(b[1] - F)
    dF, dS = np.abs(dF), np.abs(dS)
    res.append((np.median(dF), np.percentile(dF, 90), np.median(dS), lk, a, mean, cflag))
for r in sorted(res)[:10]:
    print("dF med %.2e p90 %.2e | dS med %.2e | L %s a %+d mean %s c %s" % r)
