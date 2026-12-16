"""Final model of Praat 'Sound: Resample' when DOWNsampling (new < old), as measured (see NOTES.md).
Everything here was fitted to parselmouth 0.4.7 output; nothing is taken from any source code."""
import numpy as np

PAD = 1000          # measured (s05/s06/s14): signal sits at buffer index 1000 (only matters for the edge bin)

def fft_size(n):
    """Smallest power of two >= n + 2000 (measured: s05 'all', s06 bisection, s14a)."""
    NF = 2
    while NF < n + 2 * PAD: NF *= 2
    return NF

def lowpass(x, old, new):
    """Stage 1.  Zero-pad x into NF samples at offset 1000; real DFT; keep the first J real coefficients in the
    order DC, Re1, Im1, Re2, Im2, ...; J = floor(new/old*NF) - 2 (s13).  For even J = 2K this keeps bins
    0..K-1 completely and ONLY THE REAL PART of bin K (phase reference = buffer index 0)."""
    x = np.asarray(x, float); n = len(x); NF = fft_size(n)
    J = int(np.floor(new / old * NF)) - 2
    buf = np.zeros(NF); buf[PAD:PAD + n] = x
    X = np.fft.rfft(buf); Y = np.zeros_like(X)
    K = J // 2
    if J % 2 == 1: Y[:K + 1] = X[:K + 1]
    else:
        Y[:K] = X[:K]; Y[K] = X[K].real
    return np.fft.irfft(Y, NF)[PAD:PAD + n]       # tails outside the n samples are discarded (s07: 'seg' wins)

def interpolate(f, pos, depth=50):
    """Stage 2 on the n filtered samples only.  d = min(depth, i0+1, n-1-i0):
    outside [0,n-1] -> nearest sample; d==1 -> linear; d==2 -> Keys cubic a=-1/2 (Catmull-Rom); d>=3 -> eq. 22."""
    f = np.asarray(f, float); n = len(f); pos = np.asarray(pos, float); out = np.empty(len(pos))
    i0 = np.floor(pos).astype(np.int64); p = pos - i0
    d = np.minimum(depth, np.minimum(i0 + 1, n - 1 - i0))
    lo = pos <= 0; hi = pos >= n - 1
    out[lo] = f[0]; out[hi] = f[n - 1]
    inside = ~(lo | hi)
    exact = inside & (p == 0); out[exact] = f[i0[exact]]
    inside &= ~exact
    m = inside & (d == 1); out[m] = (1 - p[m]) * f[i0[m]] + p[m] * f[i0[m] + 1]
    m = inside & (d == 2)
    if m.any():
        t = p[m]; l = i0[m]; a = -0.5
        h1 = lambda s: (a + 2) * s**3 - (a + 3) * s**2 + 1
        h2 = lambda s: a * s**3 - 5 * a * s**2 + 8 * a * s - 4 * a
        out[m] = h2(t + 1) * f[l - 1] + h1(t) * f[l] + h1(1 - t) * f[l + 1] + h2(2 - t) * f[l + 2]
    for dd in np.unique(d[inside & (d >= 3)]):
        m = inside & (d == dd); l = i0[m][:, None]; t = p[m][:, None]
        j = np.arange(dd)[None, :]
        dl = t + j; dr = 1 - t + j                       # distances to taps l-j and l+1+j
        wl = np.sinc(dl) * (0.5 + 0.5 * np.cos(np.pi * dl / (t + dd)))
        wr = np.sinc(dr) * (0.5 + 0.5 * np.cos(np.pi * dr / (1 - t + dd)))
        out[m] = (wl * f[l - j]).sum(1) + (wr * f[l + 1 + j]).sum(1)
    return out

def resample_down(x, old, new, pos, depth=50):
    return interpolate(lowpass(x, old, new), pos, depth)
