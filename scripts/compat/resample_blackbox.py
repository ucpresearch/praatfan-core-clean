"""Re-derivation of Praat's "Sound: Resample" from the manual and black-box
measurements alone (docs/compat-findings.md, "Resampler").

The manual says: Precision > 1 means sinc interpolation "with a depth equal to
Precision"; when downsampling, "an anti-aliasing low-pass filtering is
performed prior to resampling". This script measures each stage:

  E1  upsampling an impulse (no low-pass per the manual) reads the
      interpolation kernel: compared with Boersma (1993) eq. 22;
  E2  at ratio 2 with an odd length every output lands on an input sample,
      where eq. 22 returns the sample itself, so an impulse reads the
      low-pass filter directly: compared with an ideal half-band sinc, its
      transfer function near the cutoff, and its dependence on Precision;
  E3  noise at 16 -> 11 kHz: Praat vs brick-wall low-pass + eq. 22.

Run with the repository's venv (parselmouth). Prints the numbers quoted in
the findings document.
"""
import numpy as np
import parselmouth
from parselmouth.praat import call


def resample(x, fs, to, prec):
    r = call(parselmouth.Sound(x, fs), "Resample", to, prec)
    return r.values[0], r.xs() * fs - 0.5  # values, positions in input samples


def eq22_weight(d, N, pos):
    phl = pos - np.floor(pos)
    den = np.where(d >= 0, phl + N, (1 - phl) + N)
    return np.sinc(d) * (0.5 + 0.5 * np.cos(np.pi * np.abs(d) / den))


def eq22_interp(y, pos, N):
    out = np.empty(len(pos))
    for k, x in enumerate(pos):
        i0 = int(np.floor(x))
        i = np.arange(i0 - N + 1, i0 + N + 1)
        ok = (i >= 0) & (i < len(y))
        out[k] = np.sum(y[i[ok]] * eq22_weight(x - i[ok], N, np.full(ok.sum(), x)))
    return out


def e1_kernel():
    print("E1: upsampling 11 kHz -> 16 kHz, impulse response vs eq. 22")
    fs, to, n = 11000.0, 16000.0, 4000
    for prec in (2, 5, 10, 50):
        err = 0.0
        for j in (1500, 1777, 2003):
            x = np.zeros(n); x[j] = 1.0
            y, pos = resample(x, fs, to, prec)
            i0 = np.floor(pos)
            inwin = (j >= i0 - prec + 1) & (j <= i0 + prec)
            model = np.where(inwin, eq22_weight(pos - j, prec, pos), 0.0)
            err = max(err, np.max(np.abs(y - model)))
        print(f"  precision {prec:3d}: max |Praat - eq. 22| = {err:.2e}")


def lp_response(n, j, prec=50, fs=16000.0):
    h = np.full(n, np.nan)
    for jj, par in ((j, 0), (j + 1, 1)):
        x = np.zeros(n); x[jj] = 1.0
        y, pos = resample(x, fs, fs / 2, prec)
        assert np.allclose(pos, np.round(pos), atol=1e-6)
        k = np.round(pos).astype(int) - par
        ok = (k >= 0) & (k < n)
        h[k[ok]] = y[ok]
    return h


def e2_lowpass():
    print("E2: 16 kHz -> 8 kHz, odd length: the low-pass impulse response")
    fs = 16000.0
    for n, j in ((4001, 200), (4001, 2000), (6001, 3000)):
        h = lp_response(n, j); m = np.arange(n) - j; ok = ~np.isnan(h)
        ideal = 0.5 * np.sinc(m / 2)
        far = ok & (np.abs(m) > 200)
        print(f"  n={n} j={j}: max|h - ideal half-band sinc| {np.max(np.abs(h - ideal)[ok]):.1e}; "
              f"tail rms beyond 200 samples {np.sqrt(np.mean(h[far]**2)):.2e} (ideal {np.sqrt(np.mean(ideal[far]**2)):.2e})")
        f = np.array([3600, 3900, 3990, 4000, 4010, 4100, 4400.0])
        H = [abs(np.sum(h[ok] * np.exp(-2j * np.pi * ff / fs * m[ok]))) for ff in f]
        print("     |H(f)|: " + "  ".join(f"{a:.0f} Hz {b:.3f}" for a, b in zip(f, H)))
    h5, h50, h200 = (lp_response(4001, 2000, prec=p) for p in (5, 50, 200))
    print(f"  independent of Precision: max|h5-h50| {np.nanmax(np.abs(h5-h50)):.1e}, "
          f"max|h200-h50| {np.nanmax(np.abs(h200-h50)):.1e}")


def e3_composite():
    print("E3: noise 16 kHz -> 11 kHz, Praat vs brick-wall low-pass + eq. 22")
    rng = np.random.default_rng(1)
    fs, to = 16000.0, 11000.0
    for n in (8000, 9001, 12345):
        x = rng.standard_normal(n)
        y, pos = resample(x, fs, to, 50)
        N = 1 << int(np.ceil(np.log2(n)))
        X = np.fft.rfft(x, N); X[np.arange(len(X)) * fs / N >= to / 2] = 0
        lp = np.fft.irfft(X, N)[:n]
        ym = eq22_interp(lp, pos, 50)
        s = slice(200, -200)
        print(f"  n={n}: relative rms difference {np.sqrt(np.mean((ym-y)[s]**2)/np.mean(y[s]**2)):.1e}")


if __name__ == "__main__":
    e1_kernel(); e2_lowpass(); e3_composite()
