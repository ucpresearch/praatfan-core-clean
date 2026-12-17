"""Arms for score.py: functions (wav_path, analysis) -> dict of arrays with
the keys devset.py caches. `base` is today's praatfan (Python backend);
hypothesis arms patch it."""
import numpy as np
import praatfan.pitch as _P
from praatfan.sound import Sound

_cache = {}


def _snd(path):
    if path not in _cache:
        _cache.clear()
        _cache[path] = Sound.from_file(path)
    return _cache[path]


def _run(snd, w, pitch_kw=None, hnr_kw=None):
    pitch_kw = pitch_kw or {}
    hnr_kw = hnr_kw or {}
    if w.startswith("pitch"):
        m = w[-2:]
        p = _P.sound_to_pitch(snd, method=m, **pitch_kw)
        f = np.asarray(p.values(), float)
        s = np.array([fr.candidates[0].strength if fr.candidates else np.nan for fr in p.frames])
        return {f"pitch_{m}_t": np.asarray(p.times()), f"pitch_{m}_f": f, f"pitch_{m}_s": s}
    if w.startswith("hnr"):
        m = w[-2:]
        from praatfan import harmonicity as _H
        h = (_H.sound_to_harmonicity_ac(snd, 0.01, 75, 0.1, 4.5, **hnr_kw) if m == "ac"
             else _H.sound_to_harmonicity_cc(snd, 0.01, 75, 0.1, 1.0, **hnr_kw))
        return {f"hnr_{m}_t": np.asarray(h.times), f"hnr_{m}_v": np.asarray(h.values, float)}
    if w == "int":
        from praatfan import intensity as _I
        it = _I.sound_to_intensity(snd, 100, 0, compat=bool(hnr_kw.get("compat")))
        return {"int_t": np.asarray(it.times), "int_v": np.asarray(it.values, float)}
    from praatfan import formant as _F
    fo = _F.sound_to_formant_burg(snd, 0.0, 5, 5500, 0.025, 50, compat=bool(hnr_kw.get("compat")))
    d = {"fmt_t": np.asarray(fo.times()), "fmt_n": np.array([len(fr.formants) for fr in fo.frames])}
    for k in (1, 2, 3):
        d[f"fmt_F{k}"] = np.asarray(fo.formant_values(k), float)
        d[f"fmt_B{k}"] = np.asarray(fo.bandwidth_values(k), float)
    return d


def base(path, w):
    return _run(_snd(path), w)


# ---------------------------------------------------------------------------
# Pitch hypotheses (black-box; Boersma 1993 for S). Flags:
#   S  sinc refinement (eq. 22, depth 70) of every candidate's lag AND height
#   M  silence reference = max |x| (not the 99.99th percentile)
#   C  Praat's candidate count (15 including the unvoiced)
#   R  report the bare correlation as strength (no octave-cost bonus)
import praatfan.pitch as _P
from scipy.optimize import minimize_scalar as _minimize

_oac, _occ = _P._find_autocorrelation_peaks, _P._find_cc_peaks
DEPTH = 70


def _sinc_at(r, x, depth=DEPTH):
    """Boersma (1993) eq. 22: windowed sinc over `depth` points on each side,
    taper denominators phi_l + N / phi_r + N, negative lags mirrored."""
    i0 = int(np.floor(x))
    fraction_left = x - i0
    i = np.arange(i0 - depth + 1, i0 + depth + 1)
    v = r[np.minimum(np.abs(i), len(r) - 1)]
    phi = x - i
    den = np.where(i <= i0, fraction_left + depth, (1.0 - fraction_left) + depth)
    return float(np.sum(v * np.sinc(phi) * (0.5 + 0.5 * np.cos(np.pi * np.abs(phi) / den))))


def _refine(r, cands, sr):
    out = []
    for f, s in cands:
        m = int(round(sr / f))                       # the sampled peak
        lo, hi = max(1.0, m - 1.0), min(len(r) - 1.0, m + 1.0)
        res = _minimize(lambda x: -_sinc_at(r, x), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-10})
        out.append((sr / res.x, -res.fun))
    out.sort(key=lambda c: -c[1])
    return out


_orig_acorr_full = _P._compute_autocorrelation


def _acorr_full(samples, max_lag):
    """All lags the window supports (the sinc needs lags past max_lag)."""
    return _orig_acorr_full(samples, max(max_lag, len(samples) - 1))


FLAGS = ""          # set per arm: S, K, A
VT, OC, CEIL, FLOOR = 0.45, 0.01, 600.0, 75.0


def _select(c, max_candidates):
    """K: keep r > VT/2.  A: rank by r + octave bonus, keep max_candidates,
    then drop peaks above the ceiling (Praat never selects them)."""
    if "K" in FLAGS:
        c = [x for x in c if x[1] > 0.5 * VT]
    if "A" in FLAGS:
        c = sorted(c, key=lambda x: -(x[1] + OC * np.log2(x[0] / FLOOR)))[:max_candidates]
        c = [x for x in c if x[0] <= CEIL]
    else:
        c = sorted(c, key=lambda x: -x[1])[:max_candidates]
    c.sort(key=lambda x: -x[1])
    if "O" in FLAGS:
        # octave term anchored at the ceiling: pitch.py adds OC*log2(F/floor)
        shift = OC * np.log2(CEIL / FLOOR)
        c = [(F, r - shift) for F, r in c]
    return c


def _sinc_ac(r, window_autocorrelation, min_lag, max_lag, sr, max_candidates=15, *a, **k):
    if "A" in FLAGS:
        min_lag = 2
    c, mx = _oac(r, window_autocorrelation, min_lag, max_lag, sr, 10 ** 6, *a, **k)
    if "S" in FLAGS:
        n = min(len(r), len(window_autocorrelation))
        normalized_correlation = np.array([(r[l] / r[0]) / (window_autocorrelation[l] / window_autocorrelation[0]) if window_autocorrelation[l] > 0 and r[0] > 0 else 0.0
                       for l in range(n)])
        c = _refine(normalized_correlation, c, sr)
    return _select(list(c), max_candidates), mx


def _sinc_cc(r, min_lag, max_lag, sr, max_candidates=15):
    if "A" in FLAGS:
        min_lag = 2
    c, mx = _occ(r, min_lag, max_lag, sr, 10 ** 6)
    if "S" in FLAGS:
        c = _refine(np.asarray(r, float), c, sr)
    return _select(list(c), max_candidates), mx


def _pitch_arm(flags):
    def arm(path, w):
        snd = _snd(path)
        if not w.startswith("pitch"):
            return _run(snd, w)
        global FLAGS
        FLAGS = flags
        _P._find_autocorrelation_peaks = _sinc_ac
        _P._find_cc_peaks = _sinc_cc
        if "S" in flags:
            _P._compute_autocorrelation = _acorr_full
        try:
            kw = {}
            if "M" in flags:
                kw["reference_peak"] = float(np.max(np.abs(snd.samples)))
            if "C" in flags:
                kw["max_candidates"] = 15
            d = _run(snd, w, kw)
        finally:
            _P._find_autocorrelation_peaks, _P._find_cc_peaks = _oac, _occ
            _P._compute_autocorrelation = _orig_acorr_full
        if "R" in flags:
            m = w[-2:]
            f = d[f"pitch_{m}_f"]
            v = np.isfinite(f) & (f > 0)
            d[f"pitch_{m}_s"] = d[f"pitch_{m}_s"].copy()
            d[f"pitch_{m}_s"][v] += OC * np.log2(FLOOR / f[v]) + (OC * np.log2(CEIL / FLOOR) if "O" in flags else 0.0)
        return d
    return arm


for _fl in ("R", "SR", "MR", "CR", "SMR", "SMCR", "SMKR", "SMCKR", "SMCKAR", "MCKAR", "MOR", "SMOR", "SMKAOR", "SMCKAOR"):
    globals()["p_" + _fl] = _pitch_arm(_fl)


# ---------------------------------------------------------------------------
# E: Boersma (1993) eq. 22 exactly as printed. r upsampled in the frequency
# domain to half-sample lags (dtau = dt/2); maxima found on that grid and
# refined with Brent within +-dtau; kernel tapered with (phi + N); N is the
# smaller of 500 and the largest N with (nl + N) dtau < half the window.
_orig_acorr = _P._compute_autocorrelation
_half = {}


def _acorr_stash(samples, max_lag):
    r = _orig_acorr(samples, max_lag)
    n = len(samples)
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    X = np.fft.rfft(samples, n=nfft)
    pw = X.real ** 2 + X.imag ** 2
    rh = np.fft.irfft(pw, n=2 * nfft) * 2.0     # r at lags k/2, k = 0..
    _half[id(r)] = (rh[: 2 * n], n)
    if len(_half) > 64:
        _half.pop(next(iter(_half)))
    return r


def _eq22(r, tau, N):
    """r: values at grid lags 0..len-1 (grid units); tau in grid units."""
    nl = int(np.floor(tau))
    fraction_left = tau - nl
    fraction_right = 1.0 - fraction_left
    n = np.arange(1, N + 1)
    il = np.abs(nl + 1 - n)                       # nr - n = nl + 1 - n, mirrored
    ir = nl + n
    ir = np.where(ir < len(r), ir, len(r) - 1)
    a = fraction_left + n - 1
    b = fraction_right + n - 1
    left = r[il] * np.sinc(a) * (0.5 + 0.5 * np.cos(np.pi * a / (fraction_left + N)))
    right = r[ir] * np.sinc(b) * (0.5 + 0.5 * np.cos(np.pi * b / (fraction_right + N)))
    return float(left.sum() + right.sum())


def _eq22_ac(r, window_autocorrelation, min_lag, max_lag, sr, max_candidates=15, *a, **k):
    c0, mx = _oac(r, window_autocorrelation, min_lag, max_lag, sr, 10 ** 6, *a, **k)
    if id(r) not in _half or id(window_autocorrelation) not in _half:
        return _select(list(c0), max_candidates), mx
    rh, n = _half[id(r)]
    wh, _ = _half[id(window_autocorrelation)]
    if rh[0] <= 0:
        return [], 0.0
    L = min(len(rh), len(wh))
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized_correlation = np.where(wh[:L] > 0, (rh[:L] / rh[0]) / (wh[:L] / wh[0]), 0.0)
    half_window = n / 2.0                         # in samples
    lo_lag = 2 * (2 if "A" in FLAGS else min_lag)  # grid units (half samples)
    hi_lag = 2 * max_lag
    cands = []
    for m in range(max(1, lo_lag), min(hi_lag, L - 2) + 1):
        if normalized_correlation[m] > normalized_correlation[m - 1] and normalized_correlation[m] > normalized_correlation[m + 1]:
            Nmax = int(np.ceil(2 * half_window)) - m - 1   # (nl + N) * dt/2 < half window
            N = max(1, min(500, Nmax))
            res = _minimize(lambda x: -_eq22(normalized_correlation, x, N), bounds=(m - 1.0, m + 1.0),
                            method="bounded", options={"xatol": 1e-10})
            lag = res.x / 2.0
            if lag > 0:
                cands.append((sr / lag, -res.fun))
    return _select(cands, max_candidates), mx


def _pitch_arm_e(flags):
    inner = _pitch_arm(flags.replace("E", ""))

    def arm(path, w):
        global FLAGS
        if not w.startswith("pitch") or w.endswith("cc"):
            return inner(path, w)
        _P._compute_autocorrelation = _acorr_stash
        orig_sinc_ac = globals()["_sinc_ac"]
        try:
            globals()["_sinc_ac"] = _eq22_ac
            return _pitch_arm_inner_e(path, w, flags)
        finally:
            globals()["_sinc_ac"] = orig_sinc_ac
            _P._compute_autocorrelation = _orig_acorr
    return arm


def _pitch_arm_inner_e(path, w, flags):
    global FLAGS
    snd = _snd(path)
    FLAGS = flags
    _P._find_autocorrelation_peaks = _eq22_ac
    try:
        kw = {"reference_peak": float(np.max(np.abs(snd.samples)))} if "M" in flags else {}
        d = _run(snd, w, kw)
    finally:
        _P._find_autocorrelation_peaks = _oac
    m = w[-2:]
    if "R" in flags:
        f = d[f"pitch_{m}_f"]; v = np.isfinite(f) & (f > 0)
        d[f"pitch_{m}_s"] = d[f"pitch_{m}_s"].copy()
        d[f"pitch_{m}_s"][v] += OC * np.log2(FLOOR / f[v]) + (OC * np.log2(CEIL / FLOOR) if "O" in flags else 0.0)
    return d


for _fl in ("EMOR", "EMKAOR"):
    globals()["p_" + _fl] = _pitch_arm_e(_fl)


def compat(path, w):
    """The real compat=True switch in praatfan.pitch (Python)."""
    snd = _snd(path)
    if w.startswith("hnr") or w.startswith("int") or w == "fmt":
        return _run(snd, w, hnr_kw={"compat": True})
    if not w.startswith("pitch"):
        return _run(snd, w)
    return _run(snd, w, {"compat": True})


def _robust_peak(samples):
    """praatfan's default silence reference: the element at rank
    floor(0.9999 * (n - 1)) of |x| (as in praatfan.pitch)."""
    a = np.sort(np.abs(np.asarray(samples, float)))
    return float(a[int(np.floor(0.9999 * (len(a) - 1)))]) if len(a) else 0.0


def compat_robust(path, w):
    """compat=True everywhere, but pitch and HNR keep praatfan's robust
    (99.99th percentile) silence reference instead of Praat's max |x|: the
    candidate setting that copies Praat except for that treatment."""
    snd = _snd(path)
    ref = _robust_peak(snd.samples)
    if w.startswith("hnr"):
        return _run(snd, w, hnr_kw={"compat": True, "reference_peak": ref})
    if w.startswith("pitch"):
        return _run(snd, w, {"compat": True, "reference_peak": ref})
    return _run(snd, w, hnr_kw={"compat": True})


# ---------------------------------------------------------------------------
# The Rust engine through the pipe binary (PIPE env, default the repo build).
import json as _json
import os as _os
import subprocess as _sp

_PIPE = _os.environ.get("PIPE", _os.path.join(_os.path.dirname(__file__), "..", "..", "rust",
                                               "target", "release", "praatfan-open-pipe"))
_PIPE_TYPES = {"pitch_ac": {"type": "pitch_ac"}, "pitch_cc": {"type": "pitch_cc"},
               "hnr_ac": {"type": "harmonicity_ac"}, "hnr_cc": {"type": "harmonicity_cc"},
               "int": {"type": "intensity"}, "fmt": {"type": "formant_burg"}}


def _arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def _rust(path, w, compat_value):
    req = {"wav_path": path, "analyses": [_PIPE_TYPES[w]]}
    if compat_value:
        req["compat"] = compat_value
    out = _json.loads(_sp.run([_PIPE], input=_json.dumps(req), capture_output=True,
                              text=True, check=True).stdout)
    assert out["ok"], out
    r = out["results"][0]
    if w.startswith("pitch"):
        m = w[-2:]
        return {f"pitch_{m}_t": _arr(r["times"]), f"pitch_{m}_f": _arr(r["frequencies"]),
                f"pitch_{m}_s": _arr(r["strengths"])}
    if w.startswith("hnr"):
        return {f"{w}_t": _arr(r["times"]), f"{w}_v": _arr(r["values"])}
    if w == "int":
        return {"int_t": _arr(r["times"]), "int_v": _arr(r["values"])}
    d = {"fmt_t": _arr(r["times"]), "fmt_n": np.asarray(r["n_formants"])}
    for k in (1, 2, 3):
        d[f"fmt_F{k}"] = _arr(r[f"F{k}"])
        d[f"fmt_B{k}"] = _arr(r[f"B{k}"])
    return d


def rust_base(path, w):
    return _rust(path, w, None)


def rust_compat(path, w):
    return _rust(path, w, "praat")
