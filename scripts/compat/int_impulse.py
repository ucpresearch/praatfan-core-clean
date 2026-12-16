"""Intensity: Praat's analysis window read from unit impulses, and the fit
that gives the compat window constant (docs/compat-findings.md,
"Intensity").

With "subtract mean" off, one frame's value for a unit impulse at sample k
is 10 log10(w_k / sum(w) / 4e-10), so sweeping k across a frame gives the
window's weights directly, with no assumption about its shape.

The fit then starts from nothing. Three things are free: the window's
centre (every whole and half sample within two samples of the largest
weight), its half width in samples (continuous) and a shape parameter. Two
one-parameter shapes are tried, a Kaiser window I0(b sqrt(1 - x^2)) and a
Gaussian exp(-a x^2) with its edge value subtracted, each started from
shape parameters 3, 10, 20, 40 and 60 so that no value is favoured. The
score is the rms difference of log weights over the nonzero weights. The
manual names the window ("Kaiser-20; sidelobes below -190 dB") but does not
give this value.

    python scripts/compat/int_impulse.py
"""
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.special import i0e


def weights(sr, minp):
    n = sr
    half = int(3.2 / minp * sr) + 120
    ks = np.arange(n // 2 - half, n // 2 + half)
    w = np.zeros(len(ks))
    tj = None
    for a, k in enumerate(ks):
        x = np.zeros(n)
        x[k] = 1.0
        it = call(parselmouth.Sound(x, sr), "To Intensity", minp, 0, "no")
        t, v = it.xs(), it.values[0]
        j = int(np.argmin(np.abs(t - 0.5)))
        tj = t[j]
        if np.isfinite(v[j]) and v[j] > -299:
            w[a] = 4e-10 * 10 ** (v[j] / 10)
    return ks, w, tj


def kaiser(x, b):
    # I0(b s) / I0(b), through the scaled Bessel function to stay finite
    s = np.sqrt(np.clip(1 - x * x, 0, None))
    return i0e(b * s) * np.exp(b * (s - 1.0))


def gauss(x, a):
    return (np.exp(-a * x * x) - np.exp(-a)) / (1 - np.exp(-a))


def score(shape, p, x, logw):
    if np.any(np.abs(x) >= 1) or p <= 0:
        return 1e9
    m = shape(x, p)
    m = m / m.sum()
    return float(np.sqrt(np.mean((np.log(m) - logw) ** 2)))


def fit(shape, pos, logw, peak):
    from scipy.optimize import minimize
    reach = float(np.max(np.abs(pos - peak))) + 2.0
    found = []
    for centre in peak + np.arange(-2.0, 2.01, 0.5):
        for start in (3.0, 10.0, 20.0, 40.0, 60.0):
            f = lambda v: score(shape, v[1], (pos - centre) / v[0], logw)
            r = minimize(f, [reach + 1.0, start], method="Nelder-Mead",
                         options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
            found.append((r.fun, centre, r.x[0], r.x[1], start))
    found.sort()
    return found


def main():
    for sr, minp in ((16000, 100.0), (8000, 200.0), (16000, 75.0), (22050, 133.0)):
        ks, w, tj = weights(sr, minp)
        nz = np.nonzero(w)[0]
        peak = float(ks[int(np.argmax(w))])
        print(f"sr {sr}, floor {minp:g} Hz: frame at {tj:.6f} s = sample position {tj * sr - 0.5:.4f}; "
              f"{len(nz)} nonzero weights, samples {ks[nz[0]]}..{ks[nz[-1]]}, largest at {peak:.0f}; "
              f"3.2/floor = {3.2 / minp * sr:.4f} samples")
        ws = w / w.sum()
        logw = np.log(ws[nz])
        pos = ks[nz].astype(float)
        for name, shape in (("Kaiser", kaiser), ("Gaussian", gauss)):
            found = fit(shape, pos, logw, peak)
            err, centre, half, p, start = found[0]
            others = [f for f in found if f[1] != centre]
            agree = [f for f in found if f[1] == centre and f[0] < 10 * err + 1e-12]
            print(f"  best {name}: shape parameter {p:.7f}, half width {half:.4f} samples, centre {centre:.1f}; "
                  f"rms log error {err:.1e}; reached from starts {sorted(f[4] for f in agree)}; "
                  f"best other centre {others[0][0]:.1e}")


if __name__ == "__main__":
    main()
