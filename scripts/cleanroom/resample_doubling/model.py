"""Reference implementation (measured, black-box) of what Praat 6.1.38 "Sound: Resample..." returns
when the new rate is twice the old one.  Everything here was fitted to Praat's output; see NOTES.md.

  trigger : |new/old - 2| < 1e-6               (Precision and n do not matter)
  output  : 2n samples, dx_out = dx_in/2 (exactly, even if new != 2*old), x1_out = x1_in - dx_in/4
  values  : 1. N = smallest power of two >= n + 2000
            2. buffer of N zeros, x copied to positions 1000 .. 1000+n-1
            3. real FFT of length N:  X_k, k = 0..N/2
            4. U = ceil(N/20).  Number the real components e = 0..N-1 in the order
                   Re X_0, Re X_1, Im X_1, Re X_2, Im X_2, ..., Re X_{N/2-1}, Im X_{N/2-1}, Re X_{N/2}
               and multiply component e by  clip((N-2-e)/U, 0, 1).
               (So Re and Im of one bin get DIFFERENT gains in the ramp: for bin k = N/2-1-q, q = 0..(U-1)/2,
                Re gets (2q+1)/U and Im gets 2q/U; the Nyquist bin gets 0; everything below the ramp gets 1.)
            5. zero-extend the spectrum to length 2N (bins N/2+1..N are 0), inverse real FFT of length 2N, times 2
               (i.e. scaled so that a pass-band sinusoid keeps its amplitude)
            6. output i (0..2n-1) = sample 2000 + i of that
  Precision is ignored.
"""
import math
import numpy as np

def is_doubling(old, new):
    return abs(new/old - 2.0) < 1e-6

def resample_double(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    N = 1
    while N < n + 2000:
        N *= 2
    buf = np.zeros(N)
    buf[1000:1000 + n] = x
    X = np.fft.rfft(buf)
    K = N // 2
    U = math.ceil(N / 20)
    gain = np.clip((N - 2 - np.arange(N)) / U, 0.0, 1.0)
    g_re = np.empty(K + 1); g_im = np.zeros(K + 1)
    g_re[0] = gain[0]
    g_re[1:K] = gain[1:N - 1:2]
    g_im[1:K] = gain[2:N - 1:2]
    g_re[K] = gain[N - 1]            # = 0
    Y = np.zeros(N + 1, dtype=complex)
    Y[:K + 1] = g_re * X.real + 1j * g_im * X.imag
    z = np.fft.irfft(Y, 2 * N) * 2.0
    return z[2000:2000 + 2 * n]

def grid_double(x1_in, dx_in, n):
    """(nout, x1_out, dx_out) observed in the doubling case."""
    return 2 * n, x1_in - 0.25 * dx_in, 0.5 * dx_in
