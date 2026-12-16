"""Candidate full model, parametrised.  Low-pass: zero-pad into a length-NF buffer at offset o, real DFT,
keep the first J real coefficients in the order [DC, re1, im1, re2, im2, ..., re_Nyq], inverse.
Stage 2: Boersma eq. 22 interpolation, either on the n-sample segment ('seg') or on the whole buffer ('buf')."""
import numpy as np
def interp_matrix(pos, n, depth=50):
    """W[k, i]: weight of sample i for output position pos[k] (eq. 22; depth shrinks at the ends)."""
    pos = np.asarray(pos, float); W = np.zeros((len(pos), n))
    for k, x in enumerate(pos):
        if x <= 0: W[k, 0] = 1.0; continue              # step 12: nearest sample outside the signal
        if x >= n - 1: W[k, n - 1] = 1.0; continue
        l = int(np.floor(x)); p = x - l
        if p == 0.0:
            W[k, l] = 1.0; continue
        d = min(depth, l + 1, n - 1 - l)
        if d == 1:                                       # step 12: linear
            W[k, l] = 1 - p; W[k, l + 1] = p; continue
        if d == 2:                                       # step 12: Keys cubic, a = -1/2
            a = -0.5
            h1 = lambda s: (a + 2) * s**3 - (a + 3) * s**2 + 1
            h2 = lambda s: a * s**3 - 5 * a * s**2 + 8 * a * s - 4 * a
            W[k, l - 1:l + 3] = [h2(p + 1), h1(p), h1(1 - p), h2(2 - p)]; continue
        il = np.arange(l - d + 1, l + 1); ir = np.arange(l + 1, l + d + 1)
        dl = x - il; dr = ir - x
        W[k, il] = np.sinc(dl) * (0.5 + 0.5 * np.cos(np.pi * dl / (p + d)))
        W[k, ir] = np.sinc(dr) * (0.5 + 0.5 * np.cos(np.pi * dr / (1 - p + d)))
    return W
def lowpass_buffer(x, NF, o, J):
    n = len(x); buf = np.zeros(NF); buf[o:o + n] = x
    X = np.fft.rfft(buf)
    K = J // 2                      # J = 2K   -> bins 0..K-1 fully, bin K real part only  (J even)
    Y = np.zeros_like(X)            # J = 2K+1 -> bins 0..K fully                           (J odd)
    if J % 2 == 1:
        Y[:K + 1] = X[:K + 1]
    else:
        Y[:K] = X[:K]
        if J > 0 and K < len(X): Y[K] = X[K].real
    return np.fft.irfft(Y, NF)
def model(x, pos, NF, o, J, variant="seg", depth=50):
    n = len(x); f = lowpass_buffer(x, NF, o, J)
    if variant == "seg": return interp_matrix(pos, n, depth) @ f[o:o + n]
    return interp_matrix(np.asarray(pos) + o, NF, depth) @ f
