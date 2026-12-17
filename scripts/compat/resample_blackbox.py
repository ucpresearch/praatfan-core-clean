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
  E3  noise at 16 -> 11 kHz: Praat vs brick-wall low-pass + eq. 22;
  E4  the low-pass exactly: FFT size, zero padding and where the spectrum
      is cut, searched at ratio 2 and then across ratios;
  E5  the interpolation next to both ends: upsampled impulses at every
      input position read each output's weights;
  E6  the full model (E1, E4, E5) against Praat at several rates.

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
    fraction_left = pos - np.floor(pos)
    den = np.where(d >= 0, fraction_left + N, (1 - fraction_left) + N)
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


def packed_lowpass(x, N, a, p):
    """FFT of length N with x after a zeros; zero every entry from index p on
    in the packed real layout (Re 0, Re 1, Im 1, Re 2, Im 2, ..., Re N/2)."""
    n = len(x); buf = np.zeros(N); buf[a:a + n] = x
    X = np.fft.rfft(buf); re = X.real.copy(); im = X.imag.copy()
    b = np.arange(len(X))
    ire = np.where(b == 0, 0, np.where(b == N // 2, N - 1, 2 * b - 1))
    re[ire >= p] = 0
    im[(b > 0) & (b < N // 2) & (2 * b >= p)] = 0
    return np.fft.irfft(re + 1j * im, N)[a:a + n]


def e4_cut():
    print("E4: the low-pass. Ratio 2, odd n (stage 2 is the identity there):")
    rng = np.random.default_rng(3)
    fs = 16000.0
    for n in (4001, 5001):
        x = rng.standard_normal(n)
        y, pos = resample(x, fs, fs / 2, 50); k = np.round(pos).astype(int)
        best = []
        for N in (8192, 16384):
            for a in (0, 500, 1000, (N - n) // 2):
                for p in range(N // 2 - 4, N // 2 + 5):
                    e = np.sqrt(np.mean((packed_lowpass(x, N, a, p)[k] - y) ** 2) / np.mean(y ** 2))
                    best.append((e, N, a, p - N // 2))
        best.sort()
        print(f"  n={n}: best (rel rms, N, padding, p - N/2): {best[0]}; next {best[1][0]:.1e}")
    print("  across ratios (N = next power of 2 >= n + 2000, padding 1000), best p - up*N:")
    rng = np.random.default_rng(5)
    for fs, to, n in ((16000, 11000, 7001), (16000, 11025, 9000), (48000, 10000, 20000), (22050, 16000, 12345)):
        x = rng.standard_normal(n); y, pos = resample(x, fs, to, 50)
        N = 1 << int(np.ceil(np.log2(n + 2000))); up = to / fs
        s = slice(100, -100)
        res = sorted((np.sqrt(np.mean((eq22_interp(packed_lowpass(x, N, 1000, p), pos, 50) - y)[s] ** 2)
                              / np.mean(y[s] ** 2)), p) for p in range(int(up * N) - 4, int(up * N) + 2))
        print(f"  {fs:.0f} -> {to:.0f}: p = floor(up*N) {res[0][1] - int(up * N):+d}, interior rel rms {res[0][0]:.1e} (next {res[1][0]:.1e})")


def e5_edges():
    print("E5: weights next to the ends (11 -> 16 kHz, precision 10, n = 400)")
    fs, to, n, P = 11000.0, 16000.0, 400, 10
    W = np.array([resample(np.eye(n)[j], fs, to, P)[0] for j in range(n)]).T
    pos = resample(np.zeros(n), fs, to, P)[1]
    for k in list(range(0, 6)) + list(range(len(pos) - 6, len(pos))):
        x = pos[k]; i0 = int(np.floor(x)); nz = np.nonzero(np.abs(W[k]) > 1e-15)[0]
        print(f"  out {k:3d} x={x:8.3f} taps {nz.min()}..{nz.max()} weights {np.round(W[k][nz][:4], 6)}"
              f"{' ...' if len(nz) > 4 else ''}  min(P, i0+1, n-1-i0) = {min(P, i0 + 1, n - 1 - i0)}")


def full_model(x, fs, to, pos, P):
    """E4 low-pass (downsampling only) + eq. 22 with the E5 depth rule."""
    n = len(x)
    if to < fs:
        N = 1 << int(np.ceil(np.log2(n + 2000)))
        x = packed_lowpass(x, N, 1000, int(to / fs * N) - 2)
    out = np.empty(len(pos))
    for k, xp in enumerate(pos):
        i0 = int(np.floor(xp)); D = min(P, i0 + 1, n - 1 - i0); t = xp - i0
        if D <= 0:
            out[k] = x[0] if xp < 0.5 * n else x[n - 1]
        elif D == 1:
            out[k] = x[i0] * (1 - t) + x[i0 + 1] * t
        elif D == 2:
            a, b, c, d = x[i0 - 1:i0 + 3]
            out[k] = (a * (-t**3 + 2*t*t - t) + b * (3*t**3 - 5*t*t + 2)
                      + c * (-3*t**3 + 4*t*t + t) + d * (t**3 - t*t)) / 2
        else:
            i = np.arange(i0 - D + 1, i0 + D + 1)
            out[k] = np.sum(x[i] * eq22_weight(xp - i, D, np.full(len(i), xp)))
    return out


def e6_full():
    print("E6: full model vs Praat (max |difference|)")
    rng = np.random.default_rng(11)
    for fs, to, n, P in ((16000, 11000, 7001, 50), (22050, 16000, 12345, 50), (48000, 10000, 20000, 50),
                         (44100, 11025, 30000, 50), (11000, 16000, 3000, 50), (16000, 11000, 5000, 2),
                         (16000, 11000, 5000, 5), (16000, 44100, 2000, 50), (8000, 11000, 1000, 1)):
        x = rng.standard_normal(n); y, pos = resample(x, fs, to, P)
        print(f"  {fs} -> {to}, n={n}, precision {P}: {np.max(np.abs(full_model(x, fs, to, pos, P) - y)):.1e}")


if __name__ == "__main__":
    e1_kernel(); e2_lowpass(); e3_composite(); e4_cut(); e5_edges(); e6_full()
