"""s91: Resample precision 1 details: (a) the s90 misfits point by point; (b) exact x2; (c) values outside the
input centres: exactly 0?; (d) downsampling: impulse response extent, and y vs linear interpolation of the input."""
import numpy as np
from common import *
from s90_resample_p1 import rs
rng = np.random.default_rng(8)
def setup(sr, new, n, x=None):
    x = rng.standard_normal(n) * 0.1 if x is None else x
    y, xmin, xmax, x1, dx = rs(x, sr, new); pos = (x1 + np.arange(len(y)) * dx) * sr - 0.5
    return x, y, pos
print("(a) misfit points (index, pos, y, linear, y/linear)")
for sr, new, n in ((16000, 48000, 1000), (16000, 48000, 1237), (8000, 10000, 1237)):
    x, y, pos = setup(sr, new, n); lin = np.interp(pos, np.arange(n), x)
    bad = np.where((np.abs(y - lin) > 1e-10) & (pos > 0) & (pos < n - 1))[0]
    print(f"   {sr}->{new} n {n}: {len(bad)} of {len(y)} points differ; first: " + "; ".join(f"i={i} pos={pos[i]:.12f} y={y[i]:.6f} lin={lin[i]:.6f} x[floor]={x[int(np.floor(pos[i]))]:.6f} x[ceil]={x[int(np.ceil(pos[i]))]:.6f}" for i in bad[:3]))
    fr = pos[bad] - np.round(pos[bad]); print(f"      |pos - nearest integer| of the differing points: max {np.max(np.abs(fr)) if len(bad) else 0:.2e}")
print("(b) exact x2 upsampling: y vs linear interp, vs linear interp of positions clamped")
for sr, new, n in ((8000, 16000, 400), (11025, 22050, 400)):
    imp = np.zeros(n); imp[200] = 1.0; x, y, pos = setup(sr, new, n, imp)
    nz = np.where(np.abs(y) > 1e-12)[0]
    print(f"   {sr}->{new}: impulse at input 200 -> {len(nz)} nonzero outputs, pos range {pos[nz[0]]:.2f}..{pos[nz[-1]]:.2f}; values near centre: " + " ".join(f"{pos[i]-200:+.2f}:{y[i]:.4f}" for i in range(397, 405)))
    for prec in (1, 2, 50):
        y2 = rs(imp, sr, new, prec)[0]; print(f"      precision {prec}: nonzero outputs {int(np.sum(np.abs(y2) > 1e-12))}, max|y_prec - y_1| {np.max(np.abs(y2 - y)):.2e}")
print("(c) outside the input centres (upsampling, not x2): max |y|")
for sr, new, n in ((8000, 48000, 400), (11025, 48000, 1000), (16000, 22050, 1237), (8000, 11000, 400)):
    x, y, pos = setup(sr, new, n); out = (pos < -1e-9) | (pos > n - 1 + 1e-9)
    print(f"   {sr}->{new} n {n}: {int(out.sum())} outside points, max |y| there {np.max(np.abs(y[out])):.1e}; nearest inside points agree with linear: {np.max(np.abs(y[~out] - np.interp(pos[~out], np.arange(n), x))):.1e}")
print("(d) downsampling")
for sr, new, n in ((16000, 11000, 1000), (44100, 16000, 2000), (16000, 8000, 1000)):
    imp = np.zeros(n); imp[n // 2] = 1.0; x, y, pos = setup(sr, new, n, imp)
    big = np.where(np.abs(y) > 1e-9)[0]
    xr, yr, posr = setup(sr, new, n); inside = (posr >= 0) & (posr <= n - 1)
    print(f"   {sr}->{new} n {n}: impulse -> {len(big)} of {len(y)} outputs above 1e-9 (global); noise: max|y - linear interp of raw input| {np.max(np.abs(yr[inside] - np.interp(posr[inside], np.arange(n), xr))):.2e}; outside points: {[f'{v:.2e}' for v in yr[~inside]]}")
    # superposition / linearity
    a = rng.standard_normal(n); b = rng.standard_normal(n); print(f"      linearity: max|R(a+b)-R(a)-R(b)| {np.max(np.abs(rs(a + b, sr, new)[0] - rs(a, sr, new)[0] - rs(b, sr, new)[0])):.1e}")
