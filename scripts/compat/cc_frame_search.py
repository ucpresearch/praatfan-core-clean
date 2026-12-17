"""CC candidates: capture our correlation per frame (compat pipeline), then
try refinement variants against Praat's candidates (parselmouth frames)."""
import os, sys, glob
import numpy as np
import parselmouth
from parselmouth.praat import call
import praatfan.pitch as P
from praatfan.sound import Sound

ROOT = os.path.expanduser("~/local/scr/praatfan-compat")
VT, OC, FL, CE = 0.45, 0.01, 75.0, 600.0
stash = []
orig = P._compat_candidates
def grab(normalized_correlation, max_lag, sr, n_keep, *a, **k):
    stash.append((np.array(normalized_correlation), max_lag, sr, n_keep))
    return orig(normalized_correlation, max_lag, sr, n_keep, *a, **k)
P._compat_candidates = grab


def sinc_trunc(r, x, depth):
    """eq. 22 without mirroring: taps only at lags >= 0, depth limited."""
    i0 = int(np.floor(x)); fraction_left = x - i0
    d = min(depth, i0)  # left side limited by lag 0
    i = np.arange(i0 - d + 1, i0 + depth + 1)
    i = i[(i >= 0) & (i < len(r))]
    phi = x - i
    den = np.where(i <= i0, fraction_left + depth, (1 - fraction_left) + depth)
    return float(np.sum(r[i] * np.sinc(phi) * (0.5 + 0.5 * np.cos(np.pi * np.abs(phi) / den))))


def sinc_sym(r, x, depth):
    """eq. 22 with the depth limited symmetrically by distance to lag 0."""
    i0 = int(np.floor(x))
    d = min(depth, i0, len(r) - 2 - i0)
    fraction_left = x - i0
    i = np.arange(i0 - d + 1, i0 + d + 1)
    phi = x - i
    den = np.where(i <= i0, fraction_left + d, (1 - fraction_left) + d)
    return float(np.sum(r[i] * np.sinc(phi) * (0.5 + 0.5 * np.cos(np.pi * np.abs(phi) / den))))


def parab(r, m):
    a, b, c = r[m - 1], r[m], r[m + 1]
    den = a - 2 * b + c
    dx = 0.5 * (a - c) / den if den != 0 else 0.0
    return m + dx, b - 0.25 * (a - c) * dx


def symd(depth):
    return lambda r, m: P._brent_max(lambda q: sinc_sym(r, q, depth), m - 1.0, m + 1.0)


VARIANTS = {
    "sym5": symd(5), "sym10": symd(10), "sym20": symd(20), "sym40": symd(40),
    "mirror70": lambda r, m: P._brent_max(lambda q: P._sinc_eq22(r, q), m - 1.0, m + 1.0),
    "trunc70": lambda r, m: P._brent_max(lambda q: sinc_trunc(r, q, 70), m - 1.0, m + 1.0),
    "sym70": lambda r, m: P._brent_max(lambda q: sinc_sym(r, q, 70), m - 1.0, m + 1.0),
    "parab": parab,
}

files = sorted(glob.glob(ROOT + "/dev/timit_F*.wav"))[:int(os.environ.get("NF", "4"))]
stats = {k: [] for k in VARIANTS}
for f in files:
    stash.clear()
    snd = Sound.from_file(f)
    P.sound_to_pitch(snd, method="cc", compat=True)
    pp = call(parselmouth.Sound(f), "To Pitch (cc)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
    assert len(stash) == pp.n_frames, (len(stash), pp.n_frames)
    for i, (normalized_correlation, max_lag, sr, n_keep) in enumerate(stash):
        pc = [(c.frequency, c.strength) for c in pp.get_frame(i + 1).candidates if 75 < c.frequency <= 600]
        for F, S in pc:
            lag = sr / F; m = int(round(lag))
            # nearest sampled local maximum to Praat's lag
            ms = [k for k in range(max(2, m - 1), min(len(normalized_correlation) - 2, m + 1) + 1) if normalized_correlation[k] > normalized_correlation[k - 1] and normalized_correlation[k] > normalized_correlation[k + 1]]
            if not ms:
                continue
            m = min(ms, key=lambda k: abs(k - lag))
            for k, fn in VARIANTS.items():
                x, h = fn(normalized_correlation, m)
                stats[k].append((sr / x - F, h - S, F))
for k, v in stats.items():
    v = np.array(v)
    hi = v[:, 2] > 400
    print(f"{k:9s} n {len(v)} |dF| med {np.median(abs(v[:,0])):.2e} p90 {np.percentile(abs(v[:,0]),90):.2e} p99 {np.percentile(abs(v[:,0]),99):.2e}"
          f" | F>400: med {np.median(abs(v[hi,0])):.2e} p99 {np.percentile(abs(v[hi,0]),99):.2e} | |dS| med {np.median(abs(v[:,1])):.2e} p90 {np.percentile(abs(v[:,1]),90):.2e}")
