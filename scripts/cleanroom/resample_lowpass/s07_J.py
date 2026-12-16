"""Step 7: cut-off rule and stage-2 boundary treatment for arbitrary ratios.
For a rate pair and n: NF and o from steps 5/6 (o=1000), sweep J = number of kept real coefficients over
EVERY value 0..NF, for both stage-2 variants ('seg': interpolate inside the n samples only, 'buf': interpolate
the whole filtered buffer, tails included).  Score: max|model - Praat| on Gaussian noise."""
import numpy as np, sys
from common import praat_resample
from model import *
def nf_rule(n):                       # provisional, from step 6
    NF = 2
    while NF < n + 2000: NF *= 2
    return NF
def sweepJ(n, old, new, o=1000, seed=0, NF=None, verbose=True):
    rng = np.random.default_rng(seed); x = rng.standard_normal(n)
    y, pos = praat_resample(x, old, new)
    NF = NF or nf_rule(n)
    buf = np.zeros(NF); buf[o:o + n] = x; X = np.fft.rfft(buf)
    m = np.arange(NF)
    out = {}
    for variant in ("seg", "buf"):
        W = interp_matrix(pos, n) if variant == "seg" else interp_matrix(pos + o, NF)
        Wf = np.zeros((len(pos), NF)); 
        if variant == "seg": Wf[:, o:o + n] = W
        else: Wf = W
        # contribution of each real coefficient j to the output: columns of C
        FW = np.fft.rfft(Wf, axis=1)                       # sum_m W[k,m] e^{-i 2 pi q m/NF}
        C = np.zeros((len(pos), NF + 1))
        # coefficient order: DC, re1, im1, ..., re_Nyq
        C[:, 1] = X[0].real / NF * FW[:, 0].real            # DC -> after keeping 1 coefficient
        q = np.arange(1, NF // 2)
        # re_q part: (2/NF) Re(X_q) sum_m W cos(2 pi q m/NF) ; im_q part: -(2/NF) Im(X_q) sum_m W sin(..)
        C[:, 2 * q] = 2 / NF * X[q].real[None, :] * FW[:, q].real
        C[:, 2 * q + 1] = 2 / NF * X[q].imag[None, :] * FW[:, q].imag
        C[:, NF] = X[NF // 2].real / NF * FW[:, NF // 2].real
        Y = np.cumsum(C, axis=1)                           # Y[:, J] = output keeping first J coefficients
        err = np.abs(Y - y[:, None]).max(axis=0)
        order = np.argsort(err)
        out[variant] = (order[0], err[order[0]], order[1], err[order[1]])
        if verbose:
            print(f"  {old}->{new} n={n} NF={NF} {variant}: best J={order[0]} err={err[order[0]]:.2e} | next J={order[1]} err={err[order[1]]:.2e} | J/NF={order[0]/NF:.6f} ratio*NF={new/old*NF:.3f}", flush=True)
    return out, NF
if __name__ == "__main__":
    pairs = [(16000, 8000), (16000, 11000), (22050, 16000), (44100, 10000), (48000, 11000), (8000, 5000)]
    for old, new in pairs:
        for n in (200, 301):
            sweepJ(n, old, new)
