"""Step 14: (a) NF for even n / non-2 ratios / tiny n: for each case sweep EVERY power of two NF from the first
>= n up to 2^17 and EVERY J in 0..NF (offset fixed at 1000 when it fits, else 0), score on noise.
(b) offset and basis at non-2 ratios: with NF, J fixed, sweep EVERY o in [0,NF-n] (signal must fit) for
'cos kept' (J even as found) versus 'sin kept' at the edge bin."""
import numpy as np, sys
from common import praat_resample
from model import *
from s07_J import sweepJ
print("(a) NF sweep   (slow, ~25 GB RAM; run with argument 'b' to skip)")
for old, new in (() if sys.argv[1:] == ["b"] else ((16000, 11000), (44100, 10000))):
    for n in (5, 12, 47, 48, 49, 50, 2095, 2096, 2097, 2098, 6191, 6192, 6193, 6194):
        res = []
        e = int(np.ceil(np.log2(n + 1001)))      # buffer must hold offset 1000 + n ... also try smaller with o=0
        for ee in range(int(np.ceil(np.log2(n))), 18):
            NF = 2 ** ee; o = 1000 if NF >= n + 1000 else 0
            out, _ = sweepJ(n, old, new, o=o, NF=NF, verbose=False)
            J, err, J2, err2 = out["seg"]; res.append((err, NF, J, o))
        res.sort()
        print(f"  {old}->{new} n={n}: best NF={res[0][1]} J={res[0][2]} err={res[0][0]:.2e} | next NF={res[1][1]} err={res[1][0]:.2e}  u-J={new/old*res[0][1]-res[0][2]:.3f}", flush=True)
print("(b) offset sweep")
def nf_rule(n):
    NF = 2
    while NF < n + 2000: NF *= 2
    return NF
for old, new in [(16000, 8000), (16000, 11000), (22050, 16000), (44100, 10000), (48000, 11000), (8000, 5000)]:
    for n in (200, 2500):
        NF = nf_rule(n); u = new / old * NF; J = int(np.floor(u)) - 2; K = J // 2
        x = np.random.default_rng(3).standard_normal(n); y, pos = praat_resample(x, old, new)
        W = interp_matrix(pos, n)
        # full bins < K : independent of o
        buf = np.zeros(NF); buf[:n] = x; X = np.fft.rfft(buf)
        if J % 2 == 1:      # odd J: bin K kept completely -> the operator is shift-invariant, offset cannot matter
            X[K + 1:] = 0; e = np.abs(W @ np.fft.irfft(X, NF)[:n] - y).max()
            print(f"  {old}->{new} n={n} NF={NF} J={J} odd: no edge function; err={e:.2e} for EVERY offset (exact tie)", flush=True); continue
        X[K:] = 0; base = W @ np.fft.irfft(X, NF)[:n]
        r = y - base
        th = 2 * np.pi * K / NF; m = np.arange(n)
        res = []
        for name, phi in (("cos", 0.0), ("sin", -np.pi / 2)):
            for o0 in range(0, NF - n + 1, 2048):
                o = np.arange(o0, min(NF - n + 1, o0 + 2048))[:, None]
                B = np.cos(th * (m[None, :] + o) + phi)               # chunk x n
                pred = 2 / NF * (B @ x)[:, None] * (B @ W.T)          # chunk x nout
                e = np.abs(pred - r[None, :]).max(axis=1)
                res += [(e[j], name, o0 + j) for j in range(len(e))]
        res.sort()
        tied = sorted((b, o) for e, b, o in res if e < 1e-11); nt = next(e for e, b, o in res if e >= 1e-11)
        print(f"  {old}->{new} n={n} NF={NF} K={K}: best err={res[0][0]:.2e} tied(<1e-11)={tied[:6]}{'...' if len(tied)>6 else ''} best non-tied={nt:.2e}; no-edge-term err={np.abs(r).max():.2e}", flush=True)
