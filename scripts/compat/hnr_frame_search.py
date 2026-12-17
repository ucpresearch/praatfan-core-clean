"""HNR (AC), one frame at a time: Praat's HNR turned back into r
(r = 10^(h/10) / (1 + 10^(h/10))) against one AC frame under several
window conventions. Best peak = highest r over lags 2 .. sr/min_pitch."""
import os, glob, itertools
import numpy as np
import parselmouth
from parselmouth.praat import call
import praatfan.pitch as P

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
MINP, PPW = 75.0, 4.5


def frame_r(x, sr, t, o):
    dur = PPW / MINP * (2 if o["win"] == "gauss2" else 1)
    n = int(round(dur * sr))
    if o["odd"] and n % 2 == 0:
        n += 1
    c = int(np.floor(t * sr + 0.5)) if o["c"] == "round" else int(np.floor(t * sr - 0.5 + 0.5))
    start = c - n // 2
    if start < 0 or start + n > len(x):
        return None
    seg = x[start:start + n]
    seg = seg - seg.mean()
    if o["win"] == "hann":
        w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
    else:
        w = P._gaussian_window(n)
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    ac = lambda v: np.fft.irfft(np.abs(np.fft.rfft(v, nfft)) ** 2, nfft)[:n]
    r = ac(seg * w); window_autocorrelation = ac(w)
    if r[0] <= 0:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized_correlation = np.where(window_autocorrelation > 0, (r / r[0]) / (window_autocorrelation / window_autocorrelation[0]), 0.0)
    max_lag = int(np.floor(sr / MINP))
    best = 0.0
    for m in range(2, max_lag + 1):
        if normalized_correlation[m] > normalized_correlation[m - 1] and normalized_correlation[m] > normalized_correlation[m + 1]:
            _, h = P._brent_max(lambda q: P._sinc_eq22(normalized_correlation, q), m - 1.0, m + 1.0)
            best = max(best, h)
    return best


probes = []
for f in sorted(glob.glob(ROOT + "/dev/timit_*.wav"))[:12]:
    s = parselmouth.Sound(f); x = s.values[0]; sr = s.sampling_frequency
    h = call(s, "To Harmonicity (ac)", 0.01, 75, 0.1, 4.5)
    for t, v in list(zip(h.xs(), h.values[0]))[::4]:
        if np.isfinite(v) and v > 3:
            q = 10 ** (v / 10)
            probes.append((x, sr, t, q / (1 + q)))
print("probes", len(probes))
res = []
for win, odd, c in itertools.product(["hann", "gauss2"], [False, True], ["round", "half"]):
    o = dict(win=win, odd=odd, c=c)
    d = [frame_r(x, sr, t, o) for x, sr, t, _ in probes]
    d = np.array([a - r for a, (_, _, _, r) in zip(d, probes) if a is not None])
    res.append((np.median(np.abs(d)), np.percentile(np.abs(d), 90), np.mean(d), o))
for r in sorted(res, key=lambda z: z[0]):
    print(f"|dr| med {r[0]:.2e} p90 {r[1]:.2e} mean {r[2]:+.2e} {r[3]}")
