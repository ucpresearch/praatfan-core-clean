"""Parametrized forward model used by the sweeps (model.py is the final frozen version).
 buffer of N zeros, x at offset o; real FFT; element gains; spectrum zero-extended to 2N; inverse; out[i] = z[i0 + i].
 Element order (my parametrization only): e = 0..N-1 = [re0, re1, im1, re2, im2, ..., re_{N/2-1}, im_{N/2-1}, re_{N/2}]
 gain(e) = clip((T - e)/U, 0, 1)."""
import numpy as np
def taper(N, T, U):
    return np.clip((T - np.arange(N))/U, 0.0, 1.0)
def fwd(x, N, o, g, i0=None, nout=None):
    n = len(x); buf = np.zeros(N); buf[o:o+n] = x
    X = np.fft.rfft(buf); K = N//2
    gre = np.empty(K+1); gim = np.zeros(K+1)
    gre[0] = g[0]; gre[1:K] = g[1:N-1:2]; gim[1:K] = g[2:N-1:2]; gre[K] = g[N-1]
    Y = np.zeros(N+1, complex); Y[:K+1] = gre*X.real + 1j*gim*X.imag
    z = np.fft.irfft(Y, 2*N)*2
    i0 = 2*o if i0 is None else i0; nout = 2*n if nout is None else nout
    return z[(i0 + np.arange(nout)) % (2*N)]
