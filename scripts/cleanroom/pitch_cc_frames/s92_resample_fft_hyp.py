"""s92: Resample precision 1, hypotheses for the two global cases.
(1) exact x2: y[j] = spectrum-zero-padded (FFT) interpolation at input index j/2, for several paddings.
(2) downsampling: y = linear interpolation (zero outside the centers) of the input after an FFT brick-wall
    low-pass at the new Nyquist, for several paddings / cutoff-bin conventions. Reports max |difference|."""
import numpy as np, itertools
from common import *
from s90_resample_p1 import rs
rng = np.random.default_rng(9)
def pads(n):
    p2 = 1 << int(np.ceil(np.log2(n)))
    return {"none": (n, 0), "pow2, at end": (p2, 0), "2*pow2, at end": (2 * p2, 0), "pow2, centered": (p2, (p2 - n) // 2), "2*pow2 centered": (2 * p2, (2 * p2 - n) // 2), "n+2000 centered": (n + 2000, 1000), "pow2(n+2000) centered": (1 << int(np.ceil(np.log2(n + 2000))), ((1 << int(np.ceil(np.log2(n + 2000)))) - n) // 2)}
print("(1) exact x2")
for sr, n in ((8000, 400), (11025, 1000), (8000, 1237)):
    x = rng.standard_normal(n) * 0.1; y = rs(x, sr, 2 * sr)[0]; out = []
    for name, (N, off) in pads(n).items():
        z = np.zeros(N); z[off:off + n] = x; X = np.fft.rfft(z)
        for nyq in ("keep", "half", "zero"):
            Xp = np.zeros(N + 1, complex); Xp[:len(X)] = X
            if N % 2 == 0: Xp[N // 2] *= {"keep": 1, "half": 0.5, "zero": 0}[nyq]
            u = np.fft.irfft(Xp, 2 * N) * 2
            for sh in (0, 1, -1):
                v = u[2 * off + sh:2 * off + sh + 2 * n]
                if len(v) == len(y): out.append((float(np.max(np.abs(v - y))), f"pad {name}, Nyquist bin {nyq}, shift {sh}"))
    out.sort(); print(f"   {sr} n {n} (ny {len(y)}): " + "; ".join(f"{e:.1e} [{s}]" for e, s in out[:3]))
print("(2) downsampling")
for sr, new, n in ((16000, 11000, 1000), (44100, 16000, 2000), (16000, 8000, 1000), (11025, 7000, 1237)):
    x = rng.standard_normal(n) * 0.1; y, xmin, xmax, x1, dx = rs(x, sr, new); pos = (x1 + np.arange(len(y)) * dx) * sr - 0.5; out = []
    for name, (N, off) in pads(n).items():
        z = np.zeros(N); z[off:off + n] = x; X = np.fft.rfft(z); fb = np.arange(len(X)) * sr / N
        for cut in ("f < nyq", "f <= nyq", "floor bin"):
            Xc = X.copy()
            if cut == "f < nyq": Xc[fb >= new / 2] = 0
            elif cut == "f <= nyq": Xc[fb > new / 2] = 0
            else: Xc[int(np.floor(new / sr * (len(X) - 1))) + 1:] = 0
            f = np.fft.irfft(Xc, N)[off:off + n]
            v = np.interp(pos, np.arange(n), f, left=0, right=0)
            out.append((float(np.max(np.abs(v - y))), f"pad {name}, cut {cut}"))
    out.sort(); print(f"   {sr}->{new} n {n}: " + "; ".join(f"{e:.1e} [{s}]" for e, s in out[:3]))
